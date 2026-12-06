"""مولّد تلقائياً — مكتبة pretrainedmodels لـ APL.

مكتبة pretrainedmodels للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية pretrainedmodels، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

PRETRAINEDMODELS_FUNCS = {
    "بريترينيدموديلس_داتاسيتس_فوك_اقرأ_وبجيكت_لابيلس": "pretrainedmodels.datasets.voc.read_object_labels",
    "بريترينيدموديلس_داتاسيتس_فوك_اقرأ_وبجيكت_لابيلس_كسف": "pretrainedmodels.datasets.voc.read_object_labels_csv",
    "بريترينيدموديلس_داتاسيتس_فوك_اقرأ_يماج_لابيل": "pretrainedmodels.datasets.voc.read_image_label",
    "بريترينيدموديلس_داتاسيتس_فوك_اكتب_وبجيكت_لابيلس_كسف": "pretrainedmodels.datasets.voc.write_object_labels_csv",
    "بريترينيدموديلس_داتاسيتس_فوك_جد_يماجيس_كلاسيفيكاتيون": "pretrainedmodels.datasets.voc.find_images_classification",
    "بريترينيدموديلس_داتاسيتس_فوك_دونلود_فوك_2007": "pretrainedmodels.datasets.voc.download_voc2007",
    "بريترينيدموديلس_داتاسيتس_فوك_فوك_2007_كلاسيفيكاتيون": "pretrainedmodels.datasets.voc.Voc2007Classification",
    "بريترينيدموديلس_داتاسيتس_فوك_فوك_2007_كلاسيفيكاتيون_جلب_رقم_كلاسيس": "pretrainedmodels.datasets.voc.Voc2007Classification.get_number_classes",
    "بريترينيدموديلس_داتاسيتس_وتيلس_حمّل_يماجينيت_كلاسيس": "pretrainedmodels.datasets.utils.load_imagenet_classes",
    "بريترينيدموديلس_داتاسيتس_وتيلس_دونلود_ورل": "pretrainedmodels.datasets.utils.download_url",
    "بريترينيدموديلس_داتاسيتس_وتيلس_متوسط_بريسيسيون_ميتير": "pretrainedmodels.datasets.utils.AveragePrecisionMeter",
    "بريترينيدموديلس_داتاسيتس_وتيلس_متوسط_بريسيسيون_ميتير_أضف": "pretrainedmodels.datasets.utils.AveragePrecisionMeter.add",
    "بريترينيدموديلس_داتاسيتس_وتيلس_متوسط_بريسيسيون_ميتير_ريسيت": "pretrainedmodels.datasets.utils.AveragePrecisionMeter.reset",
    "بريترينيدموديلس_داتاسيتس_وتيلس_متوسط_بريسيسيون_ميتير_قيمة": "pretrainedmodels.datasets.utils.AveragePrecisionMeter.value",
    "بريترينيدموديلس_داتاسيتس_وتيلس_متوسط_بريسيسيون_ميتير_متوسط_بريسيسيون": "pretrainedmodels.datasets.utils.AveragePrecisionMeter.average_precision",
    "بريترينيدموديلس_داتاسيتس_وتيلس_وارب": "pretrainedmodels.datasets.utils.Warp",
    "بريترينيدموديلس_موديلس_بناسنيت_PNAS_نيت_5_لارج": "pretrainedmodels.models.pnasnet.PNASNet5Large",
    "بريترينيدموديلس_موديلس_بناسنيت_PNAS_نيت_5_لارج_فوروارد": "pretrainedmodels.models.pnasnet.PNASNet5Large.forward",
    "بريترينيدموديلس_موديلس_بناسنيت_PNAS_نيت_5_لارج_فيتوريس": "pretrainedmodels.models.pnasnet.PNASNet5Large.features",
    "بريترينيدموديلس_موديلس_بناسنيت_PNAS_نيت_5_لارج_لوجيتس": "pretrainedmodels.models.pnasnet.PNASNet5Large.logits",
    "بريترينيدموديلس_موديلس_بناسنيت_أقصى_بول": "pretrainedmodels.models.pnasnet.MaxPool",
    "بريترينيدموديلس_موديلس_بناسنيت_أقصى_بول_فوروارد": "pretrainedmodels.models.pnasnet.MaxPool.forward",
    "بريترينيدموديلس_موديلس_بناسنيت_برانتش_سيبارابليس": "pretrainedmodels.models.pnasnet.BranchSeparables",
    "بريترينيدموديلس_موديلس_بناسنيت_برانتش_سيبارابليس_فوروارد": "pretrainedmodels.models.pnasnet.BranchSeparables.forward",
    "بريترينيدموديلس_موديلس_بناسنيت_بناسنيت_5_لارج": "pretrainedmodels.models.pnasnet.pnasnet5large",
    "بريترينيدموديلس_موديلس_بناسنيت_ريلو_كونف_بن": "pretrainedmodels.models.pnasnet.ReluConvBn",
    "بريترينيدموديلس_موديلس_بناسنيت_ريلو_كونف_بن_فوروارد": "pretrainedmodels.models.pnasnet.ReluConvBn.forward",
    "بريترينيدموديلس_موديلس_بناسنيت_سيبارابل_كونف_2_د": "pretrainedmodels.models.pnasnet.SeparableConv2d",
    "بريترينيدموديلس_موديلس_بناسنيت_سيبارابل_كونف_2_د_فوروارد": "pretrainedmodels.models.pnasnet.SeparableConv2d.forward",
    "بريترينيدموديلس_موديلس_بناسنيت_سيل": "pretrainedmodels.models.pnasnet.Cell",
    "بريترينيدموديلس_موديلس_بناسنيت_سيل_أساس": "pretrainedmodels.models.pnasnet.CellBase",
    "بريترينيدموديلس_موديلس_بناسنيت_سيل_أساس_سيل_فوروارد": "pretrainedmodels.models.pnasnet.CellBase.cell_forward",
    "بريترينيدموديلس_موديلس_بناسنيت_سيل_ستيم_0": "pretrainedmodels.models.pnasnet.CellStem0",
    "بريترينيدموديلس_موديلس_بناسنيت_سيل_ستيم_0_فوروارد": "pretrainedmodels.models.pnasnet.CellStem0.forward",
    "بريترينيدموديلس_موديلس_بناسنيت_سيل_فوروارد": "pretrainedmodels.models.pnasnet.Cell.forward",
    "بريترينيدموديلس_موديلس_بناسنيت_فاكتوريزيد_ريدوكتيون": "pretrainedmodels.models.pnasnet.FactorizedReduction",
    "بريترينيدموديلس_موديلس_بناسنيت_فاكتوريزيد_ريدوكتيون_فوروارد": "pretrainedmodels.models.pnasnet.FactorizedReduction.forward",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_اليكسنيت": "pretrainedmodels.models.torchvision_models.alexnet",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_حدّث_حالة_قاموس": "pretrainedmodels.models.torchvision_models.update_state_dict",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_حمّل_بريترينيد": "pretrainedmodels.models.torchvision_models.load_pretrained",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_دينسينيت_121": "pretrainedmodels.models.torchvision_models.densenet121",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_دينسينيت_161": "pretrainedmodels.models.torchvision_models.densenet161",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_دينسينيت_169": "pretrainedmodels.models.torchvision_models.densenet169",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_دينسينيت_201": "pretrainedmodels.models.torchvision_models.densenet201",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_ريسنيت_101": "pretrainedmodels.models.torchvision_models.resnet101",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_ريسنيت_152": "pretrainedmodels.models.torchvision_models.resnet152",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_ريسنيت_18": "pretrainedmodels.models.torchvision_models.resnet18",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_ريسنيت_34": "pretrainedmodels.models.torchvision_models.resnet34",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_ريسنيت_50": "pretrainedmodels.models.torchvision_models.resnet50",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_سكويزينيت_1_0": "pretrainedmodels.models.torchvision_models.squeezenet1_0",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_سكويزينيت_1_1": "pretrainedmodels.models.torchvision_models.squeezenet1_1",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_فج_11": "pretrainedmodels.models.torchvision_models.vgg11",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_فج_11_بن": "pretrainedmodels.models.torchvision_models.vgg11_bn",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_فج_13": "pretrainedmodels.models.torchvision_models.vgg13",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_فج_13_بن": "pretrainedmodels.models.torchvision_models.vgg13_bn",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_فج_16": "pretrainedmodels.models.torchvision_models.vgg16",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_فج_16_بن": "pretrainedmodels.models.torchvision_models.vgg16_bn",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_فج_19": "pretrainedmodels.models.torchvision_models.vgg19",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_فج_19_بن": "pretrainedmodels.models.torchvision_models.vgg19_bn",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_موديفي_اليكسنيت": "pretrainedmodels.models.torchvision_models.modify_alexnet",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_موديفي_دينسينيتس": "pretrainedmodels.models.torchvision_models.modify_densenets",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_موديفي_ريسنيتس": "pretrainedmodels.models.torchvision_models.modify_resnets",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_موديفي_سكويزينيتس": "pretrainedmodels.models.torchvision_models.modify_squeezenets",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_موديفي_فجس": "pretrainedmodels.models.torchvision_models.modify_vggs",
    "بريترينيدموديلس_موديلس_تورتشفيسيون_موديلس_ينسيبتيونف_3": "pretrainedmodels.models.torchvision_models.inceptionv3",
    "بريترينيدموديلس_موديلس_دبن_DPN": "pretrainedmodels.models.dpn.DPN",
    "بريترينيدموديلس_موديلس_دبن_DPN_فوروارد": "pretrainedmodels.models.dpn.DPN.forward",
    "بريترينيدموديلس_موديلس_دبن_DPN_لوجيتس": "pretrainedmodels.models.dpn.DPN.logits",
    "بريترينيدموديلس_موديلس_دبن_ادابتيف_افج_أقصى_بول_2_د": "pretrainedmodels.models.dpn.AdaptiveAvgMaxPool2d",
    "بريترينيدموديلس_موديلس_دبن_ادابتيف_افج_أقصى_بول_2_د_عامل": "pretrainedmodels.models.dpn.AdaptiveAvgMaxPool2d.factor",
    "بريترينيدموديلس_موديلس_دبن_ادابتيف_افج_أقصى_بول_2_د_فوروارد": "pretrainedmodels.models.dpn.AdaptiveAvgMaxPool2d.forward",
    "بريترينيدموديلس_موديلس_دبن_ادابتيف_افجماكس_بول_2_د": "pretrainedmodels.models.dpn.adaptive_avgmax_pool2d",
    "بريترينيدموديلس_موديلس_دبن_بن_اكت_كونف_2_د": "pretrainedmodels.models.dpn.BnActConv2d",
    "بريترينيدموديلس_موديلس_دبن_بن_اكت_كونف_2_د_فوروارد": "pretrainedmodels.models.dpn.BnActConv2d.forward",
    "بريترينيدموديلس_موديلس_دبن_بولينج_عامل": "pretrainedmodels.models.dpn.pooling_factor",
    "بريترينيدموديلس_موديلس_دبن_دبن_107": "pretrainedmodels.models.dpn.dpn107",
    "بريترينيدموديلس_موديلس_دبن_دبن_131": "pretrainedmodels.models.dpn.dpn131",
    "بريترينيدموديلس_موديلس_دبن_دبن_68": "pretrainedmodels.models.dpn.dpn68",
    "بريترينيدموديلس_موديلس_دبن_دبن_68_ب": "pretrainedmodels.models.dpn.dpn68b",
    "بريترينيدموديلس_موديلس_دبن_دبن_92": "pretrainedmodels.models.dpn.dpn92",
    "بريترينيدموديلس_موديلس_دبن_دبن_98": "pretrainedmodels.models.dpn.dpn98",
    "بريترينيدموديلس_موديلس_دبن_دوال_مسار_بلوك": "pretrainedmodels.models.dpn.DualPathBlock",
    "بريترينيدموديلس_موديلس_دبن_دوال_مسار_بلوك_فوروارد": "pretrainedmodels.models.dpn.DualPathBlock.forward",
    "بريترينيدموديلس_موديلس_دبن_كات_بن_اكت": "pretrainedmodels.models.dpn.CatBnAct",
    "بريترينيدموديلس_موديلس_دبن_كات_بن_اكت_فوروارد": "pretrainedmodels.models.dpn.CatBnAct.forward",
    "بريترينيدموديلس_موديلس_دبن_ينبوت_بلوك": "pretrainedmodels.models.dpn.InputBlock",
    "بريترينيدموديلس_موديلس_دبن_ينبوت_بلوك_فوروارد": "pretrainedmodels.models.dpn.InputBlock.forward",
    "بريترينيدموديلس_موديلس_ريسنيكست_ريس_ني_كست_101_32_كس_4_د": "pretrainedmodels.models.resnext.ResNeXt101_32x4d",
    "بريترينيدموديلس_موديلس_ريسنيكست_ريس_ني_كست_101_32_كس_4_د_فوروارد": "pretrainedmodels.models.resnext.ResNeXt101_32x4d.forward",
    "بريترينيدموديلس_موديلس_ريسنيكست_ريس_ني_كست_101_32_كس_4_د_لوجيتس": "pretrainedmodels.models.resnext.ResNeXt101_32x4d.logits",
    "بريترينيدموديلس_موديلس_ريسنيكست_ريس_ني_كست_101_64_كس_4_د": "pretrainedmodels.models.resnext.ResNeXt101_64x4d",
    "بريترينيدموديلس_موديلس_ريسنيكست_ريس_ني_كست_101_64_كس_4_د_فوروارد": "pretrainedmodels.models.resnext.ResNeXt101_64x4d.forward",
    "بريترينيدموديلس_موديلس_ريسنيكست_ريس_ني_كست_101_64_كس_4_د_لوجيتس": "pretrainedmodels.models.resnext.ResNeXt101_64x4d.logits",
    "بريترينيدموديلس_موديلس_ريسنيكست_ريسنيكست_101_32_كس_4_د": "pretrainedmodels.models.resnext.resnext101_32x4d",
    "بريترينيدموديلس_موديلس_ريسنيكست_ريسنيكست_101_64_كس_4_د": "pretrainedmodels.models.resnext.resnext101_64x4d",
    "بريترينيدموديلس_موديلس_سينيت_SE_بوتلينيك": "pretrainedmodels.models.senet.SEBottleneck",
    "بريترينيدموديلس_موديلس_سينيت_SE_ريس_ني_كست_بوتلينيك": "pretrainedmodels.models.senet.SEResNeXtBottleneck",
    "بريترينيدموديلس_موديلس_سينيت_SE_ريس_نيت_بوتلينيك": "pretrainedmodels.models.senet.SEResNetBottleneck",
    "بريترينيدموديلس_موديلس_سينيت_SE_مودول": "pretrainedmodels.models.senet.SEModule",
    "بريترينيدموديلس_موديلس_سينيت_SE_مودول_فوروارد": "pretrainedmodels.models.senet.SEModule.forward",
    "بريترينيدموديلس_موديلس_سينيت_SE_نيت": "pretrainedmodels.models.senet.SENet",
    "بريترينيدموديلس_موديلس_سينيت_SE_نيت_فوروارد": "pretrainedmodels.models.senet.SENet.forward",
    "بريترينيدموديلس_موديلس_سينيت_SE_نيت_فيتوريس": "pretrainedmodels.models.senet.SENet.features",
    "بريترينيدموديلس_موديلس_سينيت_SE_نيت_لوجيتس": "pretrainedmodels.models.senet.SENet.logits",
    "بريترينيدموديلس_موديلس_سينيت_بوتلينيك": "pretrainedmodels.models.senet.Bottleneck",
    "بريترينيدموديلس_موديلس_سينيت_بوتلينيك_فوروارد": "pretrainedmodels.models.senet.Bottleneck.forward",
    "بريترينيدموديلس_موديلس_سينيت_سي_ريسنيت_101": "pretrainedmodels.models.senet.se_resnet101",
    "بريترينيدموديلس_موديلس_سينيت_سي_ريسنيت_152": "pretrainedmodels.models.senet.se_resnet152",
    "بريترينيدموديلس_موديلس_سينيت_سي_ريسنيت_50": "pretrainedmodels.models.senet.se_resnet50",
    "بريترينيدموديلس_موديلس_سينيت_سي_ريسنيكست_101_32_كس_4_د": "pretrainedmodels.models.senet.se_resnext101_32x4d",
    "بريترينيدموديلس_موديلس_سينيت_سي_ريسنيكست_50_32_كس_4_د": "pretrainedmodels.models.senet.se_resnext50_32x4d",
    "بريترينيدموديلس_موديلس_سينيت_سينيت_154": "pretrainedmodels.models.senet.senet154",
    "بريترينيدموديلس_موديلس_سينيت_ينيتياليز_بريترينيد_موديل": "pretrainedmodels.models.senet.initialize_pretrained_model",
    "بريترينيدموديلس_موديلس_فبريسنيت_FB_ريس_نيت": "pretrainedmodels.models.fbresnet.FBResNet",
    "بريترينيدموديلس_موديلس_فبريسنيت_FB_ريس_نيت_فوروارد": "pretrainedmodels.models.fbresnet.FBResNet.forward",
    "بريترينيدموديلس_موديلس_فبريسنيت_FB_ريس_نيت_فيتوريس": "pretrainedmodels.models.fbresnet.FBResNet.features",
    "بريترينيدموديلس_موديلس_فبريسنيت_FB_ريس_نيت_لوجيتس": "pretrainedmodels.models.fbresnet.FBResNet.logits",
    "بريترينيدموديلس_موديلس_فبريسنيت_باسيك_بلوك": "pretrainedmodels.models.fbresnet.BasicBlock",
    "بريترينيدموديلس_موديلس_فبريسنيت_باسيك_بلوك_فوروارد": "pretrainedmodels.models.fbresnet.BasicBlock.forward",
    "بريترينيدموديلس_موديلس_فبريسنيت_بوتلينيك": "pretrainedmodels.models.fbresnet.Bottleneck",
    "بريترينيدموديلس_موديلس_فبريسنيت_بوتلينيك_فوروارد": "pretrainedmodels.models.fbresnet.Bottleneck.forward",
    "بريترينيدموديلس_موديلس_فبريسنيت_فبريسنيت_101": "pretrainedmodels.models.fbresnet.fbresnet101",
    "بريترينيدموديلس_موديلس_فبريسنيت_فبريسنيت_152": "pretrainedmodels.models.fbresnet.fbresnet152",
    "بريترينيدموديلس_موديلس_فبريسنيت_فبريسنيت_18": "pretrainedmodels.models.fbresnet.fbresnet18",
    "بريترينيدموديلس_موديلس_فبريسنيت_فبريسنيت_34": "pretrainedmodels.models.fbresnet.fbresnet34",
    "بريترينيدموديلس_موديلس_فبريسنيت_فبريسنيت_50": "pretrainedmodels.models.fbresnet.fbresnet50",
    "بريترينيدموديلس_موديلس_فبريسنيت_كونف_3_كس_3": "pretrainedmodels.models.fbresnet.conv3x3",
    "بريترينيدموديلس_موديلس_فجم_VGGM": "pretrainedmodels.models.vggm.VGGM",
    "بريترينيدموديلس_موديلس_فجم_VGGM_فوروارد": "pretrainedmodels.models.vggm.VGGM.forward",
    "بريترينيدموديلس_موديلس_فجم_سباتيال_كروس_طبّق_LRN": "pretrainedmodels.models.vggm.SpatialCrossMapLRN",
    "بريترينيدموديلس_موديلس_فجم_سباتيال_كروس_طبّق_LRN_فوروارد": "pretrainedmodels.models.vggm.SpatialCrossMapLRN.forward",
    "بريترينيدموديلس_موديلس_فجم_فجم": "pretrainedmodels.models.vggm.vggm",
    "بريترينيدموديلس_موديلس_فجم_لامبدا": "pretrainedmodels.models.vggm.Lambda",
    "بريترينيدموديلس_موديلس_فجم_لامبدا_أساس": "pretrainedmodels.models.vggm.LambdaBase",
    "بريترينيدموديلس_موديلس_فجم_لامبدا_أساس_فوروارد_بريبار": "pretrainedmodels.models.vggm.LambdaBase.forward_prepare",
    "بريترينيدموديلس_موديلس_فجم_لامبدا_فوروارد": "pretrainedmodels.models.vggm.Lambda.forward",
    "بريترينيدموديلس_موديلس_كافيريسنيت_باسيك_بلوك": "pretrainedmodels.models.cafferesnet.BasicBlock",
    "بريترينيدموديلس_موديلس_كافيريسنيت_باسيك_بلوك_فوروارد": "pretrainedmodels.models.cafferesnet.BasicBlock.forward",
    "بريترينيدموديلس_موديلس_كافيريسنيت_بوتلينيك": "pretrainedmodels.models.cafferesnet.Bottleneck",
    "بريترينيدموديلس_موديلس_كافيريسنيت_بوتلينيك_فوروارد": "pretrainedmodels.models.cafferesnet.Bottleneck.forward",
    "بريترينيدموديلس_موديلس_كافيريسنيت_ريس_نيت": "pretrainedmodels.models.cafferesnet.ResNet",
    "بريترينيدموديلس_موديلس_كافيريسنيت_ريس_نيت_فوروارد": "pretrainedmodels.models.cafferesnet.ResNet.forward",
    "بريترينيدموديلس_موديلس_كافيريسنيت_ريس_نيت_فيتوريس": "pretrainedmodels.models.cafferesnet.ResNet.features",
    "بريترينيدموديلس_موديلس_كافيريسنيت_ريس_نيت_لوجيتس": "pretrainedmodels.models.cafferesnet.ResNet.logits",
    "بريترينيدموديلس_موديلس_كافيريسنيت_كافيريسنيت_101": "pretrainedmodels.models.cafferesnet.cafferesnet101",
    "بريترينيدموديلس_موديلس_كافيريسنيت_كونف_3_كس_3": "pretrainedmodels.models.cafferesnet.conv3x3",
    "بريترينيدموديلس_موديلس_ناسنيت_NAS_نيت_A_لارج": "pretrainedmodels.models.nasnet.NASNetALarge",
    "بريترينيدموديلس_موديلس_ناسنيت_NAS_نيت_A_لارج_فوروارد": "pretrainedmodels.models.nasnet.NASNetALarge.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_NAS_نيت_A_لارج_فيتوريس": "pretrainedmodels.models.nasnet.NASNetALarge.features",
    "بريترينيدموديلس_موديلس_ناسنيت_NAS_نيت_A_لارج_لوجيتس": "pretrainedmodels.models.nasnet.NASNetALarge.logits",
    "بريترينيدموديلس_موديلس_ناسنيت_أقصى_بول_حشو": "pretrainedmodels.models.nasnet.MaxPoolPad",
    "بريترينيدموديلس_موديلس_ناسنيت_أقصى_بول_حشو_فوروارد": "pretrainedmodels.models.nasnet.MaxPoolPad.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_أول_سيل": "pretrainedmodels.models.nasnet.FirstCell",
    "بريترينيدموديلس_موديلس_ناسنيت_أول_سيل_فوروارد": "pretrainedmodels.models.nasnet.FirstCell.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_افج_بول_حشو": "pretrainedmodels.models.nasnet.AvgPoolPad",
    "بريترينيدموديلس_موديلس_ناسنيت_افج_بول_حشو_فوروارد": "pretrainedmodels.models.nasnet.AvgPoolPad.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_برانتش_سيبارابليس": "pretrainedmodels.models.nasnet.BranchSeparables",
    "بريترينيدموديلس_موديلس_ناسنيت_برانتش_سيبارابليس_ريدوكتيون": "pretrainedmodels.models.nasnet.BranchSeparablesReduction",
    "بريترينيدموديلس_موديلس_ناسنيت_برانتش_سيبارابليس_ريدوكتيون_فوروارد": "pretrainedmodels.models.nasnet.BranchSeparablesReduction.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_برانتش_سيبارابليس_ستيم": "pretrainedmodels.models.nasnet.BranchSeparablesStem",
    "بريترينيدموديلس_موديلس_ناسنيت_برانتش_سيبارابليس_ستيم_فوروارد": "pretrainedmodels.models.nasnet.BranchSeparablesStem.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_برانتش_سيبارابليس_فوروارد": "pretrainedmodels.models.nasnet.BranchSeparables.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_ريدوكتيون_سيل_0": "pretrainedmodels.models.nasnet.ReductionCell0",
    "بريترينيدموديلس_موديلس_ناسنيت_ريدوكتيون_سيل_0_فوروارد": "pretrainedmodels.models.nasnet.ReductionCell0.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_ريدوكتيون_سيل_1": "pretrainedmodels.models.nasnet.ReductionCell1",
    "بريترينيدموديلس_موديلس_ناسنيت_ريدوكتيون_سيل_1_فوروارد": "pretrainedmodels.models.nasnet.ReductionCell1.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_سيبارابل_كونف_2_د": "pretrainedmodels.models.nasnet.SeparableConv2d",
    "بريترينيدموديلس_موديلس_ناسنيت_سيبارابل_كونف_2_د_فوروارد": "pretrainedmodels.models.nasnet.SeparableConv2d.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_سيل_ستيم_0": "pretrainedmodels.models.nasnet.CellStem0",
    "بريترينيدموديلس_موديلس_ناسنيت_سيل_ستيم_0_فوروارد": "pretrainedmodels.models.nasnet.CellStem0.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_سيل_ستيم_1": "pretrainedmodels.models.nasnet.CellStem1",
    "بريترينيدموديلس_موديلس_ناسنيت_سيل_ستيم_1_فوروارد": "pretrainedmodels.models.nasnet.CellStem1.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_NAS_نيت_A_موبيل": "pretrainedmodels.models.nasnet_mobile.NASNetAMobile",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_NAS_نيت_A_موبيل_فوروارد": "pretrainedmodels.models.nasnet_mobile.NASNetAMobile.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_NAS_نيت_A_موبيل_فيتوريس": "pretrainedmodels.models.nasnet_mobile.NASNetAMobile.features",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_NAS_نيت_A_موبيل_لوجيتس": "pretrainedmodels.models.nasnet_mobile.NASNetAMobile.logits",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_أقصى_بول_حشو": "pretrainedmodels.models.nasnet_mobile.MaxPoolPad",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_أقصى_بول_حشو_فوروارد": "pretrainedmodels.models.nasnet_mobile.MaxPoolPad.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_أول_سيل": "pretrainedmodels.models.nasnet_mobile.FirstCell",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_أول_سيل_فوروارد": "pretrainedmodels.models.nasnet_mobile.FirstCell.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_افج_بول_حشو": "pretrainedmodels.models.nasnet_mobile.AvgPoolPad",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_افج_بول_حشو_فوروارد": "pretrainedmodels.models.nasnet_mobile.AvgPoolPad.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_برانتش_سيبارابليس": "pretrainedmodels.models.nasnet_mobile.BranchSeparables",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_برانتش_سيبارابليس_ريدوكتيون": "pretrainedmodels.models.nasnet_mobile.BranchSeparablesReduction",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_برانتش_سيبارابليس_ريدوكتيون_فوروارد": "pretrainedmodels.models.nasnet_mobile.BranchSeparablesReduction.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_برانتش_سيبارابليس_ستيم": "pretrainedmodels.models.nasnet_mobile.BranchSeparablesStem",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_برانتش_سيبارابليس_ستيم_فوروارد": "pretrainedmodels.models.nasnet_mobile.BranchSeparablesStem.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_برانتش_سيبارابليس_فوروارد": "pretrainedmodels.models.nasnet_mobile.BranchSeparables.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_ريدوكتيون_سيل_0": "pretrainedmodels.models.nasnet_mobile.ReductionCell0",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_ريدوكتيون_سيل_0_فوروارد": "pretrainedmodels.models.nasnet_mobile.ReductionCell0.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_ريدوكتيون_سيل_1": "pretrainedmodels.models.nasnet_mobile.ReductionCell1",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_ريدوكتيون_سيل_1_فوروارد": "pretrainedmodels.models.nasnet_mobile.ReductionCell1.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_سيبارابل_كونف_2_د": "pretrainedmodels.models.nasnet_mobile.SeparableConv2d",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_سيبارابل_كونف_2_د_فوروارد": "pretrainedmodels.models.nasnet_mobile.SeparableConv2d.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_سيل_ستيم_0": "pretrainedmodels.models.nasnet_mobile.CellStem0",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_سيل_ستيم_0_فوروارد": "pretrainedmodels.models.nasnet_mobile.CellStem0.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_سيل_ستيم_1": "pretrainedmodels.models.nasnet_mobile.CellStem1",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_سيل_ستيم_1_فوروارد": "pretrainedmodels.models.nasnet_mobile.CellStem1.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_ناسنيتاموبيل": "pretrainedmodels.models.nasnet_mobile.nasnetamobile",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_نورمال_سيل": "pretrainedmodels.models.nasnet_mobile.NormalCell",
    "بريترينيدموديلس_موديلس_ناسنيت_موبيل_نورمال_سيل_فوروارد": "pretrainedmodels.models.nasnet_mobile.NormalCell.forward",
    "بريترينيدموديلس_موديلس_ناسنيت_ناسنيتالارج": "pretrainedmodels.models.nasnet.nasnetalarge",
    "بريترينيدموديلس_موديلس_ناسنيت_نورمال_سيل": "pretrainedmodels.models.nasnet.NormalCell",
    "بريترينيدموديلس_موديلس_ناسنيت_نورمال_سيل_فوروارد": "pretrainedmodels.models.nasnet.NormalCell.forward",
    "بريترينيدموديلس_وتيلس_إلى_سباك_BGR": "pretrainedmodels.utils.ToSpaceBGR",
    "بريترينيدموديلس_وتيلس_إلى_مدى_255": "pretrainedmodels.utils.ToRange255",
    "بريترينيدموديلس_وتيلس_ترانسفورم_يماج": "pretrainedmodels.utils.TransformImage",
    "بريترينيدموديلس_وتيلس_حمّل_ترانسفورم_يماج": "pretrainedmodels.utils.LoadTransformImage",
    "بريترينيدموديلس_وتيلس_حمّل_يماج": "pretrainedmodels.utils.LoadImage",
    "بريترينيدموديلس_وتيلس_يدينتيتي": "pretrainedmodels.utils.Identity",
    "بريترينيدموديلس_وتيلس_يدينتيتي_فوروارد": "pretrainedmodels.utils.Identity.forward",
}

PRETRAINEDMODELS_CONSTS = {
}

IMPORT_MODULES = ['pretrainedmodels', 'pretrainedmodels.datasets.utils', 'pretrainedmodels.datasets.voc', 'pretrainedmodels.models.bninception', 'pretrainedmodels.models.cafferesnet', 'pretrainedmodels.models.dpn', 'pretrainedmodels.models.fbresnet', 'pretrainedmodels.models.inceptionresnetv2', 'pretrainedmodels.models.inceptionv4', 'pretrainedmodels.models.nasnet', 'pretrainedmodels.models.nasnet_mobile', 'pretrainedmodels.models.pnasnet', 'pretrainedmodels.models.polynet', 'pretrainedmodels.models.resnext', 'pretrainedmodels.models.resnext_features.resnext101_32x4d_features', 'pretrainedmodels.models.resnext_features.resnext101_64x4d_features', 'pretrainedmodels.models.senet', 'pretrainedmodels.models.torchvision_models', 'pretrainedmodels.models.vggm', 'pretrainedmodels.models.xception', 'pretrainedmodels.utils']
IMPORT_CHECK = r"(?<![\w.])(?:pretrainedmodels)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

PRETRAINEDMODELS_HELP = [
    "# pretrainedmodels - مكتبة pretrainedmodels للغة APL",
]

_PRETRAINEDMODELS_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _pretrainedmodels_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in PRETRAINEDMODELS_CONSTS:
        return PRETRAINEDMODELS_CONSTS[word]
    if word in PRETRAINEDMODELS_FUNCS:
        return PRETRAINEDMODELS_FUNCS[word] + (open_paren or "")
    return match.group(0)


def PRETRAINEDMODELS_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _PRETRAINEDMODELS_TOKEN.sub(_pretrainedmodels_replace, text)
