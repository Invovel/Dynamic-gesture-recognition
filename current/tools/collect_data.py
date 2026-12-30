"""Build separate, indexed arrays from pinned public gesture sources."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sampling_study import ROOT, load

REF = ROOT / "References"
UP = REF / "upstream"
OUT = ROOT / "Database/processed"
FILES = {
    "gesture_dataset.zip": (
        "https://zenodo.org/records/17386447/files/gesture_dataset.zip",
        "7c7db93911848b7a6c94375f1b33a28a644c4c395177e964111bbf2877c8c125"),
    "ST_VL53L8CX_handposture_dataset.zip": (
        "https://raw.githubusercontent.com/STMicroelectronics/stm32ai-modelzoo-services/main/hand_posture/datasets/ST_VL53L8CX_handposture_dataset.zip",
        "1bc098a7f9bb2515173202b9998deed1d40f94df2352653d3d0c80e6a62bfb06"),
}


def prepare(fetch):
    repos = [(REF/"DD-Net", "https://github.com/fandulu/DD-Net.git",
              "f26a9994b0bafc41096fa269eab89c2757d71499")]
    for entry in json.loads((ROOT/"docs/upstream.lock.json").read_text(encoding="utf8")):
        if entry["name"] in ("hands-up","hand-gesture-recognition-mediapipe"):
            repos.append((UP/entry["name"],entry["url"],entry["commit"]))
    for path, url, sha in repos:
        if fetch and not path.exists():
            path.mkdir(parents=True)
            subprocess.run(["git","init","-q",str(path)],check=True)
            subprocess.run(["git","-C",str(path),"remote","add","origin",url],check=True)
        if not (path/".git").is_dir():
            raise FileNotFoundError(f"{path} missing. Retry with --fetch")
        def git(*args):
            return subprocess.check_output(["git","-C",str(path),*args],text=True).strip()
        if git("remote","get-url","origin") != url or git("status","--porcelain"):
            raise RuntimeError(f"Check existing checkout: {path}")
        if fetch and not git("rev-parse","--revs-only","HEAD"):
            git("fetch","--depth=1","origin",sha)
            git("checkout","-q","--detach",sha)
        if git("rev-parse","HEAD") != sha:
            raise ValueError(f"Unexpected revision: {path}")
    for name,(url,sha) in FILES.items():
        path = REF/"datasets"/name
        if fetch and not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            with urlopen(url,timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f"Unexpected download: {url}")
            with path.open("xb") as stream:
                stream.write(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected archive: {path}")


def archive_sequences(name):
    with ZipFile(REF/"datasets"/name) as archive:
        if archive.testzip() is not None:
            raise ValueError(name)
        for file in sorted(archive.namelist()):
            if not file.endswith(".npz"):
                continue
            with np.load(io.BytesIO(archive.read(file)),allow_pickle=False) as data:
                if name=="gesture_dataset.zip":
                    yield Path(file).stem.split("_")[0],file,data["array"]
                else:
                    if data["zone_head"].tolist()!=["target_status","valid","signal_per_spad","distance_mm"]:
                        raise ValueError(file)
                    yield file.split("/")[1],file,np.moveaxis(data["zone_data"],-1,0)


def kinivi(kind,n):
    base=UP/"hand-gesture-recognition-mediapipe/model"/(kind+"_classifier")
    names=(base/(kind+"_classifier_label.csv")).read_text(encoding="utf-8-sig").splitlines()
    for i,row in enumerate(np.loadtxt(base/(kind+".csv"),delimiter=",")):
        yield names[int(row[0])],str(i),row[1:].reshape(1,n,2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch",action="store_true",help="Download missing reference files")
    prepare(parser.parse_args().fetch)
    OUT.mkdir(parents=True,exist_ok=True)
    index=[]
    def pack(name,items,shape,expected):
        arrays=[]
        offset=0
        for label,source,x in items:
            if x.shape[1:]!=shape or len(x)==0 or not np.isfinite(x).all():
                raise ValueError(f"Invalid array: {name} {source}")
            index.append([name,len(arrays),label,offset,offset+len(x),source])
            arrays.append(x)
            offset+=len(x)
        if (len(arrays),offset)!=expected:
            raise ValueError(f"{name}: {(len(arrays),offset)}")
        output=OUT/(name+".npz")
        np.savez_compressed(output,values=np.concatenate(arrays))
        with np.load(output,allow_pickle=False) as check:
            if check["values"].shape!=(offset,*shape):
                raise ValueError(output)
        print(name,len(arrays),offset,shape)
    for split,count in (("train",(1960,115256)),("test",(840,49713))):
        poses,y=load(split)
        pack("shrec_"+split,((label,i,x) for i,(x,label) in enumerate(zip(poses,y))),
             (22,3),count)
    pack("certh",archive_sequences("gesture_dataset.zip"),(3,64),(40,3109))
    pack("st_l8",archive_sequences("ST_VL53L8CX_handposture_dataset.zip"),(4,64),(162,11448))
    rows=json.loads((UP/"hands-up/scripts/gesture_dataset.json").read_text())
    pack("hands_up",((r["label"],i,np.array(r["frame"])[None]) for i,r in enumerate(rows)),
         (8,8),(365,365))
    pack("kinivi_history",kinivi("point_history",16),(16,2),(5296,5296))
    pack("kinivi_pose",kinivi("keypoint",21),(21,2),(4787,4787))
    with (OUT/"index.csv").open("w",newline="",encoding="utf-8") as stream:
        w=csv.writer(stream)
        w.writerow(["dataset","item_id","label","start","stop","source"])
        w.writerows(index)


if __name__=="__main__":
    main()
