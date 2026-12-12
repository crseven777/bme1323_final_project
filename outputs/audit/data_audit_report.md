# 数据与病灶划分审计

lesion-independent within available corrected groups; patient independence unknown

映射按显式 split/index 合并，并逐图像跨尺寸核验；没有假定 CSV 行序。官方 224 NPZ 经 MD5 验证。像素去重不等于病灶独立。未计算任何 test 性能。

```json
{
  "source": "https://zenodo.org/records/10519652/files/dermamnist_224.npz?download=1",
  "medmnist_version": "3.0.2",
  "md5": "8974907d8e169bef5f5b96bc506ae45d",
  "sha256": "0143c9ae425867916d9d2a7769ed1a9b7b8c5eb9324a4bb384be6ef4d42da22d",
  "labels": {
    "0": "actinic keratoses and intraepithelial carcinoma",
    "1": "basal cell carcinoma",
    "2": "benign keratosis-like lesions",
    "3": "dermatofibroma",
    "4": "melanoma",
    "5": "melanocytic nevi",
    "6": "vascular lesions"
  },
  "repository_commit": "ac655ac5a5b93264c57d69d6d520778d915bfc89",
  "test_access": "Metadata, hashes, cross-resolution matching, grouping only; no test model inference.",
  "arrays": {
    "train": {
      "images": [
        7007,
        224,
        224,
        3
      ],
      "labels": [
        7007,
        1
      ],
      "dtype": "uint8",
      "flattened_labels": [
        7007
      ]
    },
    "val": {
      "images": [
        1003,
        224,
        224,
        3
      ],
      "labels": [
        1003,
        1
      ],
      "dtype": "uint8",
      "flattened_labels": [
        1003
      ]
    },
    "test": {
      "images": [
        2005,
        224,
        224,
        3
      ],
      "labels": [
        2005,
        1
      ],
      "dtype": "uint8",
      "flattened_labels": [
        2005
      ]
    }
  },
  "official_counts": {
    "test": {
      "images": 2005,
      "classes": {
        "0": 66,
        "1": 103,
        "2": 220,
        "3": 23,
        "4": 223,
        "5": 1341,
        "6": 29
      },
      "groups": null
    },
    "train": {
      "images": 7007,
      "classes": {
        "0": 228,
        "1": 359,
        "2": 769,
        "3": 80,
        "4": 779,
        "5": 4693,
        "6": 99
      },
      "groups": null
    },
    "val": {
      "images": 1003,
      "classes": {
        "0": 33,
        "1": 52,
        "2": 110,
        "3": 12,
        "4": 111,
        "5": 671,
        "6": 14
      },
      "groups": null
    }
  },
  "pixel_duplicate_images": 4,
  "pixel_duplicate_groups": 2,
  "pixel_label_conflicts": 0,
  "pixel_cross_split_groups": 0,
  "metadata_sha256": {
    "data/metadata/Corrected-Skin-Image-Datasets/DermaMNIST/DermaMNIST_Analysis/dermamnist_split_info.csv": "0c9b1719bf04fa9ad3cdee2a852067a8b848795624e88ea794df40fd13c099f0",
    "data/metadata/Corrected-Skin-Image-Datasets/DermaMNIST/DermaMNIST_Analysis/HAM10000_metadata.csv": "de17ec44cb25ea9c3f6378ba18d69224c740afd62e86ec2edc6a894d6aa663d3",
    "data/metadata/Corrected-Skin-Image-Datasets/DermaMNIST/HAM10000_DuplicateConfirmation/AnalysesOutputFiles/newly_discovered_duplicates.csv": "fafe916c6a97c4d6c6de3c7c93eae1f7eb601680692c25ea82c8ef595fca73c7",
    "data/metadata/Corrected-Skin-Image-Datasets/DermaMNIST/DermaMNIST_Analysis/NPZ_files/dermamnist_original.npz": "1a309fec2e33bb6aba88e7d078e5ccbb9736c84a0b415ac197eb3c8fa331e050"
  },
  "metadata_label_mismatches": 0,
  "confirmed_duplicate_pairs": 18,
  "reference28_md5": "0744692d530f8e62ec473284d019b0c7",
  "mapping_verification": {
    "strategy": "Explicit split/index join + all labels + global cross-resolution top-5 8x8 search refined at 28x28; official reference MD5. Accept all rows nearest same corrected group and own-index RMSE <=12/255.",
    "exact_index_nearest": 10011,
    "same_group_nearest": 10015,
    "max_own_rmse": 11.29475212097168,
    "median_own_rmse": 4.330568790435791,
    "reliable": true,
    "limitation": "Cross-resolution content agreement validates supplied index mapping; it is not a reconstruction from original HAM10000 JPEGs."
  },
  "original_group_overlaps": {
    "train-val": 334,
    "train-test": 644,
    "val-test": 113
  },
  "conflicting_groups_excluded": 0,
  "analysis_status": "lesion-independent within available corrected groups; patient independence unknown",
  "movement_counts": {
    "('test', 'train')": 698,
    "('test', 'val')": 80,
    "('val', 'train')": 350
  },
  "final_counts": {
    "test": {
      "images": 1227,
      "classes": {
        "0": 35,
        "1": 44,
        "2": 105,
        "3": 8,
        "4": 70,
        "5": 948,
        "6": 17
      },
      "groups": 1149,
      "group_classes": {
        "0": 32,
        "1": 38,
        "2": 90,
        "3": 8,
        "4": 61,
        "5": 904,
        "6": 16
      }
    },
    "train": {
      "images": 8055,
      "classes": {
        "0": 265,
        "1": 436,
        "2": 923,
        "3": 100,
        "4": 994,
        "5": 5221,
        "6": 116
      },
      "groups": 5667,
      "group_classes": {
        "0": 173,
        "1": 262,
        "2": 571,
        "3": 60,
        "4": 522,
        "5": 4005,
        "6": 74
      }
    },
    "val": {
      "images": 733,
      "classes": {
        "0": 27,
        "1": 34,
        "2": 71,
        "3": 7,
        "4": 49,
        "5": 536,
        "6": 9
      },
      "groups": 636,
      "group_classes": {
        "0": 23,
        "1": 27,
        "2": 60,
        "3": 5,
        "4": 31,
        "5": 482,
        "6": 8
      }
    }
  },
  "clean_group_overlaps": {
    "train-val": 0,
    "train-test": 0,
    "val-test": 0
  },
  "official_group_counts": {
    "test": {
      "images": 2005,
      "classes": {
        "0": 66,
        "1": 103,
        "2": 220,
        "3": 23,
        "4": 223,
        "5": 1341,
        "6": 29
      },
      "groups": 1866,
      "group_classes": {
        "0": 61,
        "1": 93,
        "2": 197,
        "3": 22,
        "4": 201,
        "5": 1266,
        "6": 26
      }
    },
    "train": {
      "images": 7007,
      "classes": {
        "0": 228,
        "1": 359,
        "2": 769,
        "3": 80,
        "4": 779,
        "5": 4693,
        "6": 99
      },
      "groups": 5667,
      "group_classes": {
        "0": 173,
        "1": 262,
        "2": 571,
        "3": 60,
        "4": 522,
        "5": 4005,
        "6": 74
      }
    },
    "val": {
      "images": 1003,
      "classes": {
        "0": 33,
        "1": 52,
        "2": 110,
        "3": 12,
        "4": 111,
        "5": 671,
        "6": 14
      },
      "groups": 970,
      "group_classes": {
        "0": 33,
        "1": 51,
        "2": 106,
        "3": 11,
        "4": 103,
        "5": 652,
        "6": 14
      }
    }
  }
}
```
