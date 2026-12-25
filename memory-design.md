# Memory Design — Rina's Dinner Helper

No RAG: no documents, no embeddings, no semantic search. Everything below is plain
structured data in the LangGraph `Store` (long-term, cross-session) or the
`checkpointer` (short-term, within one conversation thread). Filtering recipes by
time / allergy / repeat is ordinary code (list comprehensions over `recipes.json`),
not a search.

Two kinds of long-term memory come out of Rina's story, plus one thing that looks
like memory but isn't.

---

## 1. Household facts (semantic memory)

**What is it?**
Durable facts about a specific family member that don't change dinner to dinner.
Example from the story: *"my son Adam is allergic to nuts"*, *"my husband Tom
can't stand mushrooms"*. One is a hard allergy (safety), the other a preference
(taste) — both are "ingredients to exclude," so they live in the same structure
with a `kind` field distinguishing them.

**What is its structure?**
- Namespace: `(family_id, "people")`
- Key: the person's first name, lower-cased — `"adam"`, `"tom"`
- Value:
  ```json
  {
    "name": "Adam",
    "relation": "son",
    "allergies": ["nuts"],
    "dislikes": [],
    "updated_at": "2026-12-25"
  }
  ```
  `allergies` and `dislikes` are both lists of ingredient strings that match the
  `contains` field in `recipes.json`, so the filter is a plain set-intersection
  check, no fuzzy matching needed.

**When is it saved?**
The *model* decides **when**: it calls a tool, `remember_person_fact(name,
relation=None, allergy=None, dislike=None)`, the moment the user states a new
durable fact about a named family member in conversation (e.g. the sentence
about Adam and nuts). The *code inside the tool* decides **how**: it reads the
existing key for that name (if any), merges the new allergy/dislike into the
list (adds it if not already present — see "when it changes" below), and
`store.put`s the whole record back. The model never writes raw key/value pairs
itself; it only supplies the fact, the tool enforces the shape.

**When is it read?**
Every turn, eagerly, by a **node** — not a tool, and not conditionally. A
`load_family_context` node runs at the start of every graph invocation, does
`store.search((family_id, "people"))`, and puts the result into state (or a
system message) before the model sees the user's message. This is deliberate,
not lazy-on-demand: allergy data is safety-critical, so it must not depend on
the model remembering to call a lookup tool. It's also cheap — a family has a
handful of members, so reading it unconditionally costs nothing.

**What happens when it changes?**
Additive by default: a new allergy/dislike is **merged** into the existing list
(the tool only appends if the ingredient isn't already there — idempotent, so
saying the same fact twice doesn't duplicate it). Nothing is silently
overwritten or lost. A retraction ("Adam isn't allergic to nuts anymore") is a
distinct, explicit action — the same tool takes a `remove_allergy` /
`remove_dislike` argument and deletes that one entry from the list, rather than
the record ever going stale by default. The record itself (the key) is never
deleted, only the fields inside it are added to or removed from.

---

## 2. Meal history (episodic memory)

**What is it?**
A record of a specific dinner the family actually ate, tied to a date. Example:
*"we had Mushroom Risotto on Dec 20"*. This is what makes "no repeats in the
last week" possible — it's a log of events, not a standing fact.

**What is its structure?**
- Namespace: `(family_id, "meal_log")`
- Key: the date it was eaten, ISO format — `"2026-12-20"`
- Value:
  ```json
  { "recipe": "Mushroom Risotto", "date": "2026-12-20" }
  ```
  One key per day keeps the write simple (one dinner a day) and makes "last 7
  days" a plain string/date comparison against `context.today`, no scanning of
  unstructured text.

**When is it saved?**
The *model* decides **when**: it calls a tool, `log_meal(recipe_name,
when=None)`, when the user states — in past tense — what they actually ate
("we had the salmon tonight"), not when the bot merely suggests something
(a suggestion isn't a fact until confirmed). `when` defaults to
`context.today` if the user doesn't name a date. The *code* decides the
key/shape and does the `store.put`.

**When is it read?**
On demand, **by a tool**, only when a suggestion is actually being produced —
`get_recent_meals(family_id, today)` runs `store.search((family_id,
"meal_log"))` and filters to entries within the last 7 days of `context.today`.
Unlike household facts, this doesn't need to be loaded on every single turn
(a "hi" message doesn't need the meal log) — it's pulled right before the
recipe-filtering step, as part of the same tool call that proposes dinners
(filter recipes by: time available AND no allergy/dislike ingredient AND not
in the last-7-days set).

**What happens when it changes?**
Each date is its own key, so a second dinner logged for a date that already
has one **overwrites** that day's entry (last write wins — useful for
corrections: "actually we had X, not Y"). Entries for *different* dates never
collide, so history naturally accumulates. Old entries (older than 7 days) are
not deleted — they're simply filtered out by the date check when read. They're
kept rather than pruned, since there's no correctness reason to delete them and
they're harmless/cheap to keep.

---

## 3. Not memory: recipes and the conversation itself

- **`recipes.json`** is static reference data, not something learned from
  conversation — it doesn't change based on what Rina says, so it is loaded
  once into a plain Python list and used directly by the filtering tool. It
  never goes into the `Store` (there's nothing per-family about it, and it
  never needs a `family_id`-scoped write).
- **The conversation thread itself** (what was said this session) is handled
  by the `checkpointer` (`PostgresSaver`), keyed by `thread_id` — that's
  LangGraph's built-in short-term memory and is out of scope for this design;
  it's already wired up in `starter.py`.

---

## Summary table

| Memory | Namespace | Key | Written by | Read by | On change |
|---|---|---|---|---|---|
| Household facts | `(family_id, "people")` | person name | tool, model-triggered | node, every turn | merge (additive); explicit remove on retraction |
| Meal history | `(family_id, "meal_log")` | date | tool, model-triggered | tool, on suggestion | overwrite same date; old dates kept |
| Recipes | — (not in Store) | — | never (static file) | tool, on suggestion | n/a |

---

## Assignment requirements → where this is addressed

| Requirement | Where it's addressed |
|---|---|
| LangGraph graph in Colab, with a chatbot and tools | Graph built on top of `starter.py`'s `builder = StateGraph(...)`; tools are `remember_person_fact`, `log_meal`, and the recipe-suggestion tool (see below) |
| Long-term memory in `PostgresStore` on Supabase; conversations in `PostgresSaver`; survives a runtime restart; both created in the `dinner_homework` schema | Already wired up in `starter.py` (`store`, `checkpointer`, schema `dinner_homework`); this design only decides *what* goes into the `Store` (household facts, meal log) — nothing is kept in notebook-only variables, so a restart loses nothing |
| Recipe tool filters `recipes.json` with plain Python; recipes are never pasted into the prompt; the agent never suggests a dish not in the file | The recipe-suggestion tool loads `recipes.json` once at startup into a Python list and filters it with ordinary `if` checks (time, allergy/dislike ingredients, last-7-days); the model only ever sees the tool's filtered output, never the raw file or full list, so it cannot suggest anything outside it |
| At least one tool that writes to memory | Two: `remember_person_fact` (household facts) and `log_meal` (meal history) |
| Never suggest a dish eaten less than 7 days ago | The recipe-suggestion tool reads the `meal_log` namespace, compares each entry's date to `context.today`, and excludes any recipe eaten within the last 7 days |
| Family id and today's date come from context on every call; the model never chooses the family | Both come from LangGraph's `Context` (`family_id`, `today`, as defined in `starter.py` and passed by `ask`); every node and tool reads `family_id`/`today` from context, never from the model's own text, so the model cannot address another family's memory |
| Both secrets loaded from Colab Secrets: `OPENAI_API_KEY`, `SUPABASE_DB_URI` | Already handled in `starter.py` via `userdata.get(...)`; no secrets are hardcoded or asked of the model |
