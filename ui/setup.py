from pathlib import Path
from shutil import rmtree

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildConsole(build_py):
    def run(self):
        assets = Path(__file__).parent / "python/trax_console/static/dist"
        if not (assets / "index.html").is_file() or not any((assets / "assets").glob("*.js")):
            raise RuntimeError("Build the UI with npm ci and npm run build in ui/ before packaging.")
        # Reused setuptools build directories can retain files from previous bundles.
        staged = Path(self.build_lib) / "trax_console" / "static"
        if staged.resolve() == assets.parent.resolve():
            raise RuntimeError("The console build directory must be separate from the source tree.")
        if staged.is_dir() and not self.dry_run:
            rmtree(staged)
        super().run()


setup(cmdclass={"build_py": BuildConsole})
