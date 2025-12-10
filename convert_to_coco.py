# convert_to_coco.py  ← works perfectly with your exact annotations.xml
import xml.etree.ElementTree as ET
import json
from datetime import datetime

tree = ET.parse("annotations.xml")
root = tree.getroot()

# COCO structure
coco = {
    "info": {"year": 2025, "description": "COD The Pit dataset - Group 5"},
    "categories": [
        {"id": 1, "name": "Enemy Target"},
        {"id": 2, "name": "Friendly Target"},
        {"id": 3, "name": "Inactive Target"},
        {"id": 4, "name": "Arrow"}
    ],
    "images": [],
    "annotations": []
}

img_id = 1
ann_id = 1

# CVAT exports <track> with many <box> elements that have frame numbers
for track in root.findall("track"):
    label = track.get("label")
    cat_id = next(c["id"] for c in coco["categories"] if c["name"] == label)
    
    for box in track.findall("box"):
        if box.get("outside") == "1":
            continue
            
        frame = int(box.get("frame"))
        xtl = float(box.get("xtl"))
        ytl = float(box.get("ytl"))
        xbr = float(box.get("xbr"))
        ybr = float(box.get("ybr"))
        
        # Add image entry only once per frame
        if img_id <= frame + 1:
            while img_id <= frame + 1:
                coco["images"].append({
                    "id": img_id,
                    "width": 1280,
                    "height": 720,
                    "file_name": f"frame_{img_id-1:06d}.jpg"
                })
                img_id += 1
        
        w = xbr - xtl
        h = ybr - ytl
        
        coco["annotations"].append({
            "id": ann_id,
            "image_id": frame + 1,
            "category_id": cat_id,
            "bbox": [round(xtl, 2), round(ytl, 2), round(w, 2), round(h, 2)],
            "area": round(w * h, 2),
            "iscrowd": 0,
            "segmentation": []
        })
        ann_id += 1

# Save it
with open("data/set1/instances_default.json", "w") as f:
    json.dump(coco, f, indent=2)

print(f"Done! Created data/set1/instances_default.json with {len(coco['images'])} images and {len(coco['annotations'])} annotations")