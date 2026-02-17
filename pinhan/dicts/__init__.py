# 词典模块（数据 + 服务）

# v2: 支持 Base + User Overlay 两层词库
from pinhan.dicts.service_v2 import (
    DictionaryServiceV2,
    DictionaryService,  # 兼容别名
    PinyinUtils,
    get_dict_service,
    reset_dict_service,
)

__all__ = [
    'DictionaryServiceV2',
    'DictionaryService',
    'PinyinUtils',
    'get_dict_service',
    'reset_dict_service',
]

