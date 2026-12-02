import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from parkour.full_course import headless_server

jar, world, *args = sys.argv[1:]
with headless_server(Path(jar), Path(world), lower_landing_21=False) as env:
    subprocess.run(
        ["node", str(Path(__file__).parent / "pf.mjs"), *args], env=env, check=False
    )
