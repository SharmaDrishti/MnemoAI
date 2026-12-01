# MnemoStudio foundation

MnemoStudio is the local web interface for MnemoAI. `backend/` contains a FastAPI adapter over the existing MnemoCore public API. `frontend/` contains the React and TypeScript application. Memory Studio and Playground share one live memory session. Home introduces the engine and presents measured benchmark highlights. Research Lab charts the saved compact-storage comparison and explains its methodology. Documentation includes a section sidebar, copyable Python examples and the repository's MIT license.

## Run locally

From the MnemoAI repository root, in Terminal 1:

```bash
source .venv/bin/activate
python -m pip install -e . -r studio/backend/requirements.txt
MNEMOAI_SESSION_DIR="$PWD/data/studio_sessions" python -m uvicorn studio.backend.main:app --host 127.0.0.1 --port 8000
```

From the same repository root, in Terminal 2, with Node 20.19+ in the 20.x line or Node 22.12+:

```bash
cd studio/frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173` (or the address Vite prints). `npm run build` type-checks the shell and builds the frontend. FastAPI's generated interactive API documentation is at `http://127.0.0.1:8000/docs`.

Health checks and benchmark reads work before the model loads. Creating the first Playground session initializes MnemoCore's pinned CPU Sentence Transformer. The model can download on first use. With the model cached, run the backend with `HF_HUB_OFFLINE=1` to require offline use.

Open **Playground** and choose Guided for an introductory walkthrough or Advanced for custom budgets, policies and memory operations. The demo creates a dedicated session with a 1,700-byte active budget, then lets you store three fictional memories, search for the first, and confirm useful recall if the memory is returned and still retained. Its messages come from engine responses and events. The current session stays shared as you move between Playground and Memory Studio. Replacing or closing it requires confirmation.

Memory Studio uses color for the retained states and recorded recovery/reactivation events. Permanent deletion animates the disappearance of a node previously visible in the field. Node positions are a display layout. The list in the inspector works without WebGL. Reduced-motion preferences disable the disappearance animation and page motion. The search panel labels the browser's elapsed request time separately from engine-reported regeneration time.

For a quick end-to-end check through the Vite proxy, run the following with both servers up. The first command should report `status: ok` in JSON. The second creates an empty session and returns its ID and real storage statistics. Use that ID in the add and search requests at `http://127.0.0.1:8000/docs`.

```bash
curl -fsS http://127.0.0.1:5173/api/v1/health
curl -fsS http://127.0.0.1:5173/api/v1/sessions \
  -H 'Content-Type: application/json' -d '{}'
```

## API contract

All paths below start with `/api/v1`. The development server forwards them to FastAPI.

| Method and path | Interface use | Behavior |
| --- | --- | --- |
| `GET /health` | Shell connection check | Reports API availability and whether the model has loaded. |
| `POST /sessions` | Playground setup | Creates a session with the requested budgets. Set `persistent: true` for a saved scope or `persistent: false` for a temporary one. |
| `GET /sessions/{id}` | Memory Studio and Playground | Returns configuration, retained records and storage statistics. Studio requests `?include_history=true` for persistent status and versioned history controls. |
| `DELETE /sessions/{id}` | Delete saved session | Deletes its retained state. The close route preserves saved data. |
| `POST /sessions/{id}/memories` | Playground ingestion | Accepts `{"text":"…","metadata":{}}` and returns the stored record. |
| `POST /sessions/{id}/search` | Playground retrieval | Accepts `{"query":"…","limit":5}`. Returns source-linked windows, fallback details and reported regeneration measurements. |
| `POST /sessions/{id}/memories/{memory_id}/confirm-use` | Playground feedback | Explicitly confirms a result from the latest search. Returns memory state and stats. A null memory indicates the engine removed it under budget pressure. |
| `GET /sessions/{id}/events` | Memory Studio lifecycle timeline | Returns MnemoCore's recorded events in order. Refresh state and events after actions. |
| `GET /benchmarks/compact-dormant` | Research Lab | Returns the saved 13-history compact-versus-noncompact report, with its sample counts and configuration. No benchmark runs in the server. |

Home and Documentation can use checked-in copy and the existing Python examples. OpenAPI is also available at `/openapi.json`. For the first Memory Studio view, derive nodes from real retained records and transitions from real events. There is no public relationship-graph API in MnemoCore, so leave relationship edges out unless a public engine interface later provides them. No separate graph endpoint is needed for this stage.

The backend is single-user, loopback-only by the commands above, and intended to run with one worker. Each session has its own memory state and shares the local encoder. Engine operations run synchronously on the event-loop thread. A model load or search can temporarily delay other requests. With no session directory configured, sessions remain temporary and end on server restart.

Set `MNEMOAI_SESSION_DIR="$PWD/data/studio_sessions"` to enable saved sessions, persistent retry receipts and durable bounded undo/redo. In this mode the existing session-create call defaults to saved. Pass `{"persistent":false}` for a temporary session, use `GET /api/v1/sessions` to list saved sessions, and `POST /api/v1/sessions/{id}/close` to leave a saved session intact. `DELETE /api/v1/sessions/{id}` deletes its state. See the [durable session contract](../docs/backend_milestone_4.md) for storage, restart and recovery details.

In **Playground → Advanced → Session configuration**, turn on **Save across restarts**, then select **Use less disk space for undo history** before creating the session. The choice applies to that saved session. The session panel shows when it is enabled.


The API supports opt-in exact duplicate policies, keyed ingestion and search-bound confirmed-use receipts. New Playground scopes use `reuse`. The UI uses idempotency keys and displays acknowledged saves separately from refresh errors. Legacy HTTP callers retain the default `allow` policy and original response shapes. See the [Milestone 2 contract](../docs/backend_milestone_2.md#fastapi) for headers, result codes and the current process lifetime.

The backend also offers per-record inspection, metadata replacement and deletion, plus opt-in undo/redo. New mutation routes require the current session version. The [memory management API contract](../docs/backend_milestone_3.md#fastapi-contracts) documents Studio undo, redo, and revision conflicts.

## Browser verification for the redesigned interface

With the backend and Vite running, verify the following at `http://127.0.0.1:5173`. The production build and the in-process API checks do not exercise the browser renderer.

1. Use the main navigation to visit Home, Memory Studio, Playground, Research Lab and Documentation. On mobile, open the navigation menu and verify that it closes after selection. Confirm the engine indicator follows the local backend's availability.
2. From an empty Memory Studio, open the guided demo. Add the three fictional inputs, then search and confirm useful recall. Check that the same session and history appear when switching between Playground and Memory Studio. Use the node picker as a keyboard alternative to the canvas.
3. Verify orbit, zoom, pan, camera reset, memory inspection and the collapsible telemetry and timeline. Check the champagne recovery and teal reactivation highlights against actual events. For permanent deletion, create a new session with a 1,700-byte active budget and reversible forgetting disabled. Store two different short notes and check the disappearance against the recorded permanent-deletion event.
4. In Advanced mode, test custom budgets using the precise inputs and sliders. Confirm that canceling a reset keeps the current memory, that a budget error is readable and that search results preserve source spans and useful-recall feedback.
5. Select each Research Lab question, then change the measurement category and metric. Verify tooltips and the values table. In Documentation, search for a term from the body, follow a result and copy a code example.
6. Check desktop, tablet and phone widths for readable charts and layouts without page-level horizontal scrolling. Enable reduced motion, and try a browser with WebGL unavailable to check the visual fallback and memory picker.
7. On Home, toggle Compact and verify the illustrated vector disappears while the source text remains. Use the seven lifecycle controls and expand the technical descriptions.
8. Check the browser console for JavaScript errors or WebGL shader errors and the Network tab for failed asset or API requests.

For the motion pass, move the cursor across the hero, then scroll slowly through the pinned sequence to check that the field expands and dissolves into the next section. Check that decorative field lines and dust in Memory Studio cannot be selected, and that only actual recovery or reactivation events produce their respective highlights. In Playground, check the request and event readout during storage and retrieval. In Research Lab, select a paired comparison to open its detailed chart.

For the continuous homepage timeline, scroll through the latter quarter until the storage section enters, then reverse before and after the overlap. The same sphere arrangement should expand, disperse, and return according to scroll position while ambient rotation continues. Check a narrow viewport and reduced-motion mode as well.

The Playground's **Compare storage** mode uses two temporary sessions and the same three fictional notes, budgets, search input and policies. The compact flag is the only configuration difference. The panels show returned source spans, retained text, available storage, browser request time, server regeneration time and recorded events. This is an interactive demonstration, with the benchmark kept separately in Research Lab.

The [release candidate report](../docs/RELEASE_CANDIDATE.md) includes the focused saved-session, duplicate and restart browser checklist. Run `npm test` in the frontend directory for the request regressions.
