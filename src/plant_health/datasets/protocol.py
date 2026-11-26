"""Label counts shared by training and evaluation."""


def label_space(taxonomy):
    return {
        "raw_classes": len(taxonomy.classes),
        "healthy_classes": len(taxonomy.healthy),
        "diseased_classes": len(taxonomy.diseased),
        "coarse_classes": 1 + len(taxonomy.diseased),
    }
