# Observation and planning in the MCP agent engine

The MCP host owns observations and the final task verifier. TRAX discovers tools, schedules reads and probes, and builds planning and repair requests. Codex drafts policies. The host executes the discovered actions.

A host can mark a zero-required-argument observation tool with both readOnlyHint and traxInitialObservation in its MCP annotations. TRAX includes its response under the tool name in the initial snapshot. Existing get_robot_state, get_scene_objects and observe_scene descriptors are also supported. An unavailable read is recorded explicitly. Planning uses host observations to check effects before dependent steps. Independent verification requires a boolean passed response from verify_task.
