import os
import xml.etree.ElementTree as ET
import cv2

def voc2yolo(voc_xml_dir, img_dir, out_label_dir, class_names):
    os.makedirs(out_label_dir, exist_ok=True)

    for xml_name in os.listdir(voc_xml_dir):
        if not xml_name.endswith(".xml"):
            continue

        xml_path = os.path.join(voc_xml_dir, xml_name)
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # 获取对应图片路径：xml后缀替换为jpg
        img_name = xml_name.replace(".xml", ".jpg")
        img_path = os.path.join(img_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ 警告：图片不存在跳过 {img_path}")
            continue
        img_h, img_w = img.shape[:2]

        yolo_lines = []
        for obj in root.findall("object"):
            cls_name = obj.find("name").text
            if cls_name not in class_names:
                continue
            cls_id = class_names.index(cls_name)

            bnd = obj.find("bndbox")
            xmin = float(bnd.find("xmin").text)
            ymin = float(bnd.find("ymin").text)
            xmax = float(bnd.find("xmax").text)
            ymax = float(bnd.find("ymax").text)

            cx = (xmin + xmax) / 2.0 / img_w
            cy = (ymin + ymax) / 2.0 / img_h
            w = (xmax - xmin) / img_w
            h = (ymax - ymin) / img_h

            line = f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
            yolo_lines.append(line)

        txt_name = xml_name.replace(".xml", ".txt")
        txt_out_path = os.path.join(out_label_dir, txt_name)
        with open(txt_out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines))

    print(f"✅转换完成！输出标签：{out_label_dir}")


if __name__ == "__main__":
    # 脚本位置：members/m2_helmet/dataYOLO.py
    XML_FOLDER = "../../datasets/helmetdataset/helmetdataset/Annotations"
    IMG_FOLDER = "../../datasets/helmetdataset/helmetdataset/JPEGImages"
    TXT_OUT_FOLDER = "../../datasets/helmetdataset/helmetdataset/labels_all"

    classes = ["helmet", "without_helmet", "two_wheeler"]

    voc2yolo(XML_FOLDER, IMG_FOLDER, TXT_OUT_FOLDER, classes)
