# Console migration parity checklist

Baseline is the archived pre-migration `index.html`, `app.js`, and `app.css`. The archived HTML SHA-256 is `95abf16badcb25e62edc7db443a08decbc44e65217408dc26ec937848045e933`. The archive identifies operator capabilities to carry forward. React routes and shadcn components may combine, relocate, or redesign controls for the same workflow. A route or build passing alone does not satisfy an item. Record workflow evidence before checking it off.

## Workspace and observation
- [x] Train keeps Live context open beside the run controls and evidence on desktop, with an inline view above scenario setup on narrower screens. Browser checks at 390, 820, and 1440 pixels verified real MuJoCo simulator frames, host telemetry, and the map.

- [x] Mobile drawer, brand home, legacy Knowledge bookmark, browser Back, and active-page indicator verified at 390 and 1440 pixels.
- [x] At 390 and 1440 pixels, connected an isolated HTTP simulator from Benchmarks and switched back through the host picker. The active label matched the switch response. Settings showed the exact driver, evidence source, and execution authority reported by the active host API, and the workspace header matched the engine’s idle phase. Busy run feedback was verified separately on the fixture.
- [x] Settings sheet, theme toggle and reset, desktop sidebar preference, host setup link, and keyboard-focusable policy editor destination verified in fixture Chrome.
- [x] Simulator view renders an isolated MuJoCo frame, accepts keyboard orbit, and resets the viewpoint at 390 and 1440 pixels. The simulator and EvidenceScene integration test passed.
- [x] Top-down map renders positions from the active host. Browser labels matched the original fixture and MuJoCo coordinates at 390 and 1440 pixels respectively.
- [x] Fixture camera frames refresh on the Camera tab at 390 and 1440 pixels. A two-tab MuJoCo-to-fixture switch updates the camera and removes old map samples.
- [x] Simulator elevation and distance sliders request new angles and render decodable MuJoCo frames at 390 and 1440 pixels.
- [x] Map trail records host positions and clears on request in isolated MuJoCo at 390 and 1440 pixels.
- [x] Host state matches fixture status and freshness. An isolated dual-cup fixture produced an ambiguous binding and Chrome at 390 and 1440 pixels displayed the exact host explanation.
- [x] At 390 and 1440 pixels, the map retained three sampled positions during isolated MuJoCo motion and cleared them on request. The embedded viewer received kinematics sampled from the same simulator through a test route, cleared its accumulated trail, and issued the forced snapshot refresh request. This check did not run a reconstruction rescan against the shared service.
- [x] Mobile Chrome on an isolated fixture verified cancellation, a confirmed scenario reset, and a simulated unknown host response. The unknown outcome blocked another reset across reload until explicit operator review.
- [x] Archived HTML, JS and repository baseline checked. The target-confirmation container was empty and the helper had no caller. Hosts report ambiguous observations via scene status. Train presents that evidence without inventing a target-selection workflow.

## Train and Skills

- [x] Edited instruction and rounds reach the engine. A single Explore step on mobile and full loop on desktop enter the busy Explore stage, accept Stop, reach aborted, and reset with New run. Verified in Chrome with a deterministic delayed model on the fixture.
- [x] Alternate scenario selection and individual Explore, Compile, Execute and Repair verified on the fixture. The verifier absence appeared in revision evidence, and Follow run selected the repair draft.
- [x] Train displayed the server rejection and preserved the edited instruction at 390 and 1440 pixels. A corrected request completed Explore and New run returned to scenario setup. Verified in Chrome with an isolated fixture and a controlled rejection response. Successful execute-to-promotion is covered by the fixture and MuJoCo checks below.
- [x] Train timeline opens probe evidence and revision deep links, retains selection after reload, and returns to the active revision via Follow run. Checked against populated fixture records at 390 and 1440 pixels.
- [x] Live Explore cancellation, a recorded execution that did not pass verification, and creation of a repair draft verified in fixture Chrome.
- [x] Verified terminal outcome, promotion tag, and exact skill link checked on the isolated gantry fixture at 390 and 1440 pixels.
- [x] Probe measurement objects, call sequence, nonempty refusals, source, and execution link matched isolated MuJoCo in mobile Chrome. The model exchange deep link was verified on populated fixture Chrome.
- [x] Compile and repair attribution, exact recorded baseline, subroutines, source, diff, syntax check, and revision selection compared with an isolated MuJoCo repair run in Chrome at 390 and 1440 pixels.
- [x] Editor discard restored exact source in mobile and desktop Chrome. Edited source execution was verified on the fixture, verifier metrics and recorded actions matched MuJoCo, and journal receipts matched the isolated gantry and MuJoCo records. Lost browser receipts were tested separately without resubmission.
- [x] Multi-seed verification shows each fixture result and clears on New run. Verified in mobile Chrome.
- [x] Existing integration-test policy passed seeds 0, 1, and 2 on isolated MuJoCo and promoted to the verified branch. Chrome at 390 and 1440 pixels showed all three results and linked to the exact stored skill.
- [x] Speed optimization ran through Train on the deterministic gantry fixture. Mobile Chrome showed the recorded Pareto acceptance and opened the exact refinement revision.
- [x] Declined refinement verified in desktop Chrome using an isolated gantry fixture with a deliberately failing refinement. Train showed the engine reason and opened the exact revision.
- [x] Skills displays promotion stage and verified seeds. Candidate metadata, notes, and replay with retained notes selection verified in isolated fixture Chrome at 390 and 1440 pixels. Local and TIMS served the same verified bundle hash after the idle-state deployment.
- [x] From Knowledge, opened the recorded Python source and contract hash, then replayed the same candidate from Skills. A deliberate runtime exception produced the exact recorded attribution layer, code, summary, and observation action sequence in Chrome at 390 and 1440 pixels. The engine recorded zero model calls.
- [x] An isolated fixture replay using an unavailable tool showed the exact engine preflight rejection in Skills at 390 and 1440 pixels, including after reload, with no replay execution record. Verified matching local and TIMS bundle bytes and the updated idle state API after deployment.
- [x] Skill search, candidate and active replay availability, stale contract and other embodiment replay restrictions, and populated verified seeds and stage matched fixture records at 390 and 1440 pixels. Contract, source, notes, replay actions, and failure attribution are covered by the checks above.
- [x] At 390 and 1440 pixels, stale kinematics blocked replay and the simulator prior retained its advisory status and replay control. Compared both labels with the engine API using an isolated fixture with synthetic host identity metadata. Neither policy was replayed, and no physical host was involved.

## Research and repository

- [x] Diagnostics model deep link and record selection, prompt/response copy, and executed source copy. Verified clipboard contents in populated fixture Chrome at 390 and 1440 pixels.
- [x] Diagnostics snapshot deep link shows the recorded action, receipt, and expandable result preview. Session events render. Verified with an observation-only probe in fixture Chrome at 390 and 1440 pixels.
- [x] A pinned Diagnostics exchange transitions from running to completed and enables response copy once available. Verified in a separate mobile Chrome tab with delayed deterministic fixture output.
- [x] Selecting an execution shows the exact recorded non-idempotent journal ID in desktop Chrome using an existing gantry fixture record.
- [x] Diagnostics displayed the exact unknown and reconciled receipt states and action names from separate executions on isolated MuJoCo at 390 and 1440 pixels.
- [x] MCP contract clipboard matches the exact contract returned by fixture discovery in Chrome.
- [x] MCP discovery, Active host selection, schema, default arguments, observation call, resource response and wire log matched the fixture API at 390 and 1440 pixels. The console rejects transport overrides on all three inspector routes. External HTTP and stdio connections use launcher configuration.
- [x] Launcher-configured HTTP and stdio each discovered an isolated fixture in Chrome at 390 and 1440 pixels. The inspector seeded the declared default argument and showed the exact journal ID in the call response and Wire details. The SQLite entry matched the submitted action and arguments. These checks used fixture calls only.
- [x] Knowledge verified-tag count and workspace counters render from repository state. Checked in fixture Chrome at 390 and 1440 pixels.
- [x] Open skill notes from the repository and follow the link to replay controls. Checked against an unverified fixture candidate in Chrome at 390 and 1440 pixels.
- [x] Knowledge commit selection shows its original diff. Mobile Chrome verified cancellation, confirmed restore, and selection of the resulting unexecuted draft on Train using the temporary gantry workspace.
- [x] Knowledge refresh, active branch, populated tag names, and exact facts/constraints text verified read-only on TIMS at 390 and 1440 pixels.
- [x] Knowledge counts for recordings, recent commits, SQLite ledgers, verified tags, and model and MCP traces matched the API in Chrome at 390 and 1440 pixels after fixture replay. The same run verified the stored contract and source and the link from Knowledge to replay.
- [x] Benchmark coverage filters match API rows, and Connect HTTP opens the prefilled host form. Verified at 390 and 1440 pixels on the fixture.
- [x] Coverage link opens the archive, grid scores match archive data, selected policy shows its source hash, and the diff opens. Verified at 390 and 1440 pixels with existing archived runs.
- [x] Fixed custom HTTP host configuration and preserved the launcher actuation and reset permissions. Chrome at 390 and 1440 pixels connected an isolated MuJoCo simulator from Benchmarks, showed connection feedback and the active label and evidence source, then switched back to the fixture. The regression test verifies configuration and permission preservation.
- [x] For an archived LIBERO Object Blind task, both displayed policy sources matched the comparison API byte-for-byte. Both source hashes and the diff matched at 390 and 1440 pixels in local Chrome. Read-only TIMS checks returned identical benchmark HTML and comparison data.
- [x] Robosuite, LIBERO Spatial, LIBERO Object Blind, CafeBench, and Sim-to-Sim summary tables and original report links verified on existing archived data at 390 and 1440 pixels. Local and TIMS build identity, archive API, and Sim-to-Sim report verified after deployment.
- [x] Governance capability owner and contract match fixture API at 390 and 1440 pixels. Empty ledger and refresh verified on fixture. Populated ledger table verified read-only on TIMS.
- [x] Populated embodiment manifest and physics disclosures match active-host API values in read-only TIMS Chrome at 390 and 1440 pixels.

## Release

- [x] MCP catalog identity is invalidated by host switches, rediscovery, and console restart. In desktop and mobile fixture Chrome, a second tab switched hosts, the stale call was rejected before journaling, and a freshly discovered call produced its expected receipt. A regression test verified that a restarted console also rejects the old catalog.
- [x] MuJoCo crash-recovery and recorded-shadow operations endpoint tests passed separately. The broad suite reached its time limit during simulator-heavy tests and did not produce a full-suite verdict.
- [x] Mobile Chrome verified that a simulated lost reset response remains subject to operator reconciliation across an actual fixture console restart and page reload. The console received a new observation identity, kept the same Git history, and issued no retry. A later-suite run passed all 81 tests from test_policy.py onward. MuJoCo emitted EGL cleanup warnings after pytest finished.
- [x] A non-idempotent fixture MCP response with an explicit unknown receipt is journaled as unknown. Mobile and desktop Chrome showed the unresolved outcome, retained the lock across reload, and required wire review before acknowledgement. Four MCP protocol tests passed.
- [x] State coverage includes populated fixture and archive workflows, empty Skills, Knowledge, Diagnostics, MCP and Governance views verified in the installed preview at 390 and 1440 pixels, and the failure, busy, restart, identity drift, and partial or unknown receipt checks documented above.
- [x] Knowledge presents Facts and Constraints as individually addressable documents and uses shadcn Select for skill files and commits. Chrome verified document contents, reload, selector workflows, and the absence of page-level horizontal scrolling on Train, Skills, and Knowledge at 390 and 1440 pixels in both Slate themes.
- [x] Train uses a compact row-based timeline, an explicitly labeled instruction editor, and shadcn exploration-round selection. Chrome at 390 and 1440 pixels verified the exact edited instruction and selected round in the request, rejection feedback, corrected Explore, and return to setup.
- [x] Skills uses compact rows with readable status and host context, a full-width mobile search field, and an explicit deep-link loading state. Chrome at 390 and 1440 pixels confirmed keyboard navigation, retained search, no-match feedback, and replay gating.
- [x] All seven routes passed Chrome navigation and page-width checks at 390, 820, and 1440 pixels in Slate light and dark. Fixed wrapping for Benchmarks tabs and long Diagnostics hashes and selectors. The page-specific workflow evidence above covers the three primary pages and each research route.
- [x] Built both wheels and installed them in a clean environment outside the checkout. Core alone ran the sira CLI and had no importable console. The optional wheel ran sira-ui and served all primary React routes, referenced bundles, and the unified EvidenceScene spatial stage and assets. The retired Advanced route and legacy app assets returned 404. The current release candidate was rebuilt and re-audited after fixing setuptools staging to exclude stale hashed assets. All packaged assets matched the source byte-for-byte, including lazy chunks. Installed fixture APIs and primary routes passed in a clean environment.
- [x] Rebuilt both wheels after the final responsive changes, checked the exact packaged asset set, and clean-installed them. The installed preview passed the seven-route matrix at all three widths and both themes. Eleven targeted evolution, console, and MCP tests passed.
- [x] Rebuilt and clean-installed both wheels with the MCP unknown-receipt fix. The preview served the exact current build and passed all seven route checks across the three widths and both themes.
- [x] Custom HTTP host switching remains available in isolated or trusted deployments. The TIMS console runs with custom destinations disabled and retains its preset host picker. The restriction was verified against the adapter with an isolated fixture.
- [x] Deployed the updated console after confirming the shared service was idle. The local service and TIMS served the same build bytes across all seven routes, and read-only state checks confirmed idle and the custom-host restriction. Console, engine, and simulator services reported active.
