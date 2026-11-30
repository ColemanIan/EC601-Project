import glob
from pathlib import Path
import numpy as np
from PIL import Image
from cage.config import RAW, PROCESSED
from cage.data.io_depth import read_depth_png
from cage.data.sample_io import write_sample, write_splits


def kitti_depth():
    src = RAW / "kitti/depth/depth_selection/val_selection_cropped"
    
    ids = []
    # for img_path in sorted((src / "image").glob("*png")):

def list_files_and_lengths(src):
    file_types = [".txt", ".config", ".png", ".bin", ".cpp"]
    print(f"Directories:\n")
    items = []
    for d in glob.glob(f"{src}/**/*/", recursive=True):
        print(d)
        if len(glob.glob(f"{d}/**/*.txt", recursive=True)):
            print(f"Number of text files in {Path(d).name}: {len(glob.glob(f"{d}/**/*.txt", recursive=True))}")
        if len(glob.glob(f"{d}/**/*.config", recursive=True)):
            print(f"Config files: {glob.glob(f"{d}/**/*.config", recursive=True)}")
        if len(glob.glob(f"{d}/**/*.png", recursive=True)):
            print(f"Number of .png files: {len(glob.glob(f"{d}/**/*.png", recursive=True))}")
        if len(glob.glob(f"{d}/**/*.bin", recursive=True)):
            print(f"Number of .bin files: {len(glob.glob(f"{d}/**/*.bin", recursive=True))}")
        
        
def dir_contents(path):

    contents = glob.glob(f"{src}/*")
    print(src)
    for item in contents:
        suffix = Path(item).suffix
        if suffix:
            print(f"\tNumber of items with {suffix}: \n\t{len(glob.glob(f"{src}**/*{suffix}", recursive=True))}")
            continue
        else:
            print(f"\t{Path(item).name}")
            

if __name__ == "__main__":
    
    src = RAW / "kitti/depth/depth_selection/val_selection_cropped"
    # ids = []
    # ret = sorted((src / "image").glob("*png"))
    # print(f"length of val_selection_cropped: {len(ret)}")
    # print(f"Example: {ret[0].name}\n")
    # print(f"
    
    # list_files_and_lengths(RAW)
    dir_contents(RAW)