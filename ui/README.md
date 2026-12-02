# TRAX UI

The optional console contains a React Router v8 application, shadcn/ui components, Tailwind CSS v4, and a Python HTTP adapter. The workspace, research tools, and operator controls live in React. The observation panel embeds the EvidenceScene viewer.

## Ownership

The selected host supplies observations and advertises its capabilities. EvidenceScene owns reconstruction. The TRAX engine owns run state, policy execution, verification, and the knowledge repository. The browser reads these through the console API and sends actions only in response to operator input. Skill selection uses the policy path. Replay displays the verifier record for that path.

Saved scenarios belong to the console workspace. Settings manages their names, instructions, exploration rounds, and engine verification tasks. Train owns the run selection and submits the selected definition when an operator starts a run. Running tasks use the engine’s captured configuration.

Benchmarks → Review rounds reads the archived planar MuJoCo pilot. The benchmark runner owns the frozen drafts, development checks and votes in `frozen.json`. Its evaluator supplies the selected policies’ held-out scores in `summary.json`. The console loads this snapshot when the tab opens.

Settings → Policy review stores the maximum author–reviewer rounds for the host’s TRAX user in `$XDG_CONFIG_HOME/trax/policy-review.json` (normally `~/.config/trax/policy-review.json`). New policy-review runs capture the setting once. The default is five, and an explicit benchmark CLI limit overrides it for that experiment. Train’s scenario exploration rounds and skill replay have separate purposes.

## Page layout

Start pages on the workspace background with controls or content. Use spacing for groups and a single divider where sections need a boundary. Omit visible page titles and decorative outer cards. Use the shared color and spacing tokens for controls, selection, focus, and feedback.

## Develop

From the repository root, with Node 22.22 or later and Python 3.10 or later:

```sh
npm ci --prefix ui
npm run build --prefix ui
python -m pip install -e . -e ./ui
trax-ui --driver fixture --config examples/single_cup_coffee_config.json --workspace /tmp/trax-fixture
```

Open the address printed by the launcher. For hot reload, also run `npm run dev --prefix ui` and open the Vite server at `/trax/`. Vite proxies API requests and existing inspector assets to the local console on port 8860.

## Package

Build the UI before creating the console wheel. Distribute the console wheel alongside its matching core version. A wheel installation requires only Python.

```sh
npm ci --prefix ui
npm run build --prefix ui
python -m build --wheel .
python -m build --wheel ui
```

Install just the core wheel in applications that embed TRAX. Install both wheels to provide the `trax-ui` command. The console serves the client and API on one origin under `/trax/`. Embedded applications do not start a web listener.

For a dedicated MCP endpoint, start the console with `--mcp-url` or `--mcp-stdio`. In the MCP inspector, choose **Configured connection** to use the launcher configuration or **Active host** to discover the selected host. The launcher owns external transport configuration.

Set `TRAX_UI_DISABLE_CUSTOM_HOSTS=1` before launch to limit the console to its configured and preset hosts. This also disables the custom connection form.
