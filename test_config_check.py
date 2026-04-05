import module5_models
import module6_training

print('module5_models ALL_CONFIG_IDS type:', type(module5_models.ALL_CONFIG_IDS))
print('module5_models ALL_CONFIG_IDS[:5]:', module5_models.ALL_CONFIG_IDS[:5])
print('module6_training ALL_CONFIG_IDS type:', type(module6_training.ALL_CONFIG_IDS))
print('module6_training ALL_CONFIG_IDS[:5]:', module6_training.ALL_CONFIG_IDS[:5])
print('config order equal:', module5_models.ALL_CONFIG_IDS == module6_training.ALL_CONFIG_IDS)
