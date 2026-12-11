PYTHON ?= .venv/bin/python
TECTONIC ?= $(shell command -v tectonic 2>/dev/null || echo $(HOME)/.local/bin/tectonic)

.PHONY: test check-stdlib check-arch check-regressions self-audit demo artifacts tables figures paper paper-iros check-site reproduce

test:
	$(PYTHON) -m pytest -q

check-stdlib:
	$(PYTHON) -c "import ast, pathlib, sys; \
allowed_opt = {'mujoco_cafe_driver.py', 'mujoco_realman_cafe_driver.py', 'mujoco_so101_driver.py', 'mujoco_robosuite_driver.py', 'mujoco_towel_driver.py', 'evidencescene_bridge.py', 'visual_planning.py', 'visual_binding.py', 'dino_wm_adapter.py', 'zenoh_mcp_driver.py'}; \
bench_exempt = {'cli.py', 'mujoco_towel_driver.py'}; \
stdlib = set(sys.stdlib_module_names) | {'sira', '__future__'}; \
bad = []; \
[bad.append((p.name, mod)) for p in sorted(pathlib.Path('src/sira').glob('*.py')) \
 for node in ast.walk(ast.parse(p.read_text())) \
 for mod in ([a.name.split('.')[0] for a in node.names] if isinstance(node, ast.Import) else ([node.module.split('.')[0]] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else [])) \
 if ((mod in {'benchmarks', 'prior_work_bench'} and p.name not in bench_exempt) or (p.name not in allowed_opt and mod not in stdlib and not (p.name == 'cli.py' and mod == 'benchmarks')))]; \
assert not bad, f'Non-stdlib or forbidden benchmark imports in core: {bad}'; \
print('Core stdlib invariant OK (optional adapters:', sorted(allowed_opt), ')')"

check-arch:
	$(PYTHON) tools/check_arch.py

check-regressions:
	$(PYTHON) tools/run_benchmark_regressions.py

self-audit:
	$(PYTHON) tools/self_audit.py

demo:
	$(PYTHON) -m sira demo --task combo --lost-receipt

artifacts:
	$(PYTHON) tools/generate_paper_artifacts.py

tables: artifacts

figures: artifacts

paper: artifacts
	cd papers/sira && $(TECTONIC) --only-cached main.tex
	mv papers/sira/main.pdf papers/sira/sira.pdf
	mkdir -p docs/assets/papers
	cp papers/sira/sira.pdf docs/assets/papers/sira.pdf

paper-iros: artifacts
	cd papers/iros2027 && $(TECTONIC) --only-cached main.tex
	mv papers/iros2027/main.pdf papers/iros2027/iros2027.pdf

check-site:
	$(PYTHON) tools/generate_paper_artifacts.py --verify-site

reproduce:
	$(PYTHON) tools/reproduce_paper.py
