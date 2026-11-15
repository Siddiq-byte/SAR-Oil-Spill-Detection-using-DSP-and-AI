from pathlib import Path

root = Path(r"C:\Users\SIDDIQ\Downloads\archive\dataset")

for split in ["train", "test"]:
    image_folder = root / split / "sentinel" / "image"
    mask_folder = root / split / "sentinel" / "label"

    images = {p.stem for p in image_folder.glob("*.png")}
    masks = {p.stem for p in mask_folder.glob("*.png")}

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Masks:", len(masks))
    print("Missing masks:", len(images - masks))
    print("Missing images:", len(masks - images))