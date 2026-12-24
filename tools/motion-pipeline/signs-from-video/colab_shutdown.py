import glob
import os
import subprocess
import zipfile

from google.colab import drive, runtime

parts = "/content/drive/MyDrive/sam3d/parts"
local = "/root/work/sam3d/results-hands"


def problem():
    if not os.path.ismount("/content/drive"):
        return "Google Drive is not connected"
    if subprocess.run(["pgrep", "-f", "sam3d/run.py"], stdout=subprocess.DEVNULL).returncode == 0:
        return "the readers are still running"
    if glob.glob(local + "/*.npz"):
        return "some results are not in a zip yet"
    zips, videos = sorted(glob.glob(parts + "/*.zip")), set()
    if not zips:
        return "there are no zips on Drive"
    for path in zips:
        try:
            with zipfile.ZipFile(path) as z:
                if z.testzip():
                    return path + " is damaged"
                videos.update(z.namelist())
        except Exception as error:
            return f"{path} cannot be read ({error})"
    print(f"{len(zips)} zips on Drive, {len(videos)} of 1492 videos")


stop = problem()
if stop:
    print("NOT shutting down:", stop)
else:
    drive.flush_and_unmount()  # Waits for the uploads, and stops here with an error if they fail.
    print("Everything is uploaded. Shutting down.")
    runtime.unassign()
