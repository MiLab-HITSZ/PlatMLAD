# dataset_assets

阶段三数据集目录约定（本地离线）：

- `dataset_assets/voc2007/`
- `dataset_assets/voc2012/`
- `dataset_assets/nuswide/`
- `dataset_assets/coco/`

其中各目录最小结构如下：

## VOC2007 / VOC2012

- `files/JPEGImages/*.jpg`
- `classification_<split>.csv`

可选（当 `classification_<split>.csv` 不存在时自动从该目录生成）：

- `VOCdevkit/VOC2007/ImageSets/Main/*_<split>.txt`
- `VOCdevkit/VOC2012/ImageSets/Main/*_<split>.txt`

## NUS-WIDE

- `images/*.jpg`
- `nus_wide_data_<split>.csv`

## COCO

- `<split>_anno.json`
- `category.json`
- `<split>2014/*.jpg`（或 `adv/*.jpg` 当 split 包含 `adv`）

`CatalogDatasetProvider` 默认从本目录读取资源，也可在初始化时通过 `asset_root` 覆盖。

