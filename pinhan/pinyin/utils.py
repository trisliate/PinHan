# -*- coding: utf-8 -*-
"""
拼音工具和常量

完整的拼音表，包含所有合法拼音音节
"""

from typing import Set, Dict, List, Tuple


# ============================================================
# 完整有效拼音表（无声调，413个标准拼音）
# ============================================================

VALID_PINYINS: Set[str] = {
    # === 零声母（韵母独立成音）===
    'a', 'o', 'e', 'ai', 'ei', 'ao', 'ou', 
    'an', 'en', 'ang', 'eng', 'er',
    
    # yi 系列（整体认读）
    'yi', 'ya', 'ye', 'yao', 'you', 'yan', 'yin', 'yang', 'ying', 'yong',
    
    # wu 系列（整体认读）
    'wu', 'wa', 'wo', 'wai', 'wei', 'wan', 'wen', 'wang', 'weng',
    
    # yu 系列（整体认读）
    'yu', 'yue', 'yuan', 'yun',
    
    # === b 声母 ===
    'ba', 'bo', 'bai', 'bei', 'bao', 'ban', 'ben', 'bang', 'beng',
    'bi', 'bie', 'biao', 'bian', 'bin', 'bing',
    'bu',
    
    # === p 声母 ===
    'pa', 'po', 'pai', 'pei', 'pao', 'pou', 'pan', 'pen', 'pang', 'peng',
    'pi', 'pie', 'piao', 'pian', 'pin', 'ping',
    'pu',
    
    # === m 声母 ===
    'ma', 'mo', 'me', 'mai', 'mei', 'mao', 'mou', 'man', 'men', 'mang', 'meng',
    'mi', 'mie', 'miao', 'miu', 'mian', 'min', 'ming',
    'mu',
    
    # === f 声母 ===
    'fa', 'fo', 'fei', 'fou', 'fan', 'fen', 'fang', 'feng',
    'fu',
    
    # === d 声母 ===
    'da', 'de', 'dai', 'dei', 'dao', 'dou', 'dan', 'den', 'dang', 'deng', 'dong',
    'di', 'die', 'diao', 'diu', 'dian', 'ding',
    'du', 'duo', 'dui', 'duan', 'dun',
    
    # === t 声母 ===
    'ta', 'te', 'tai', 'tao', 'tou', 'tan', 'tang', 'teng', 'tong',
    'ti', 'tie', 'tiao', 'tian', 'ting',
    'tu', 'tuo', 'tui', 'tuan', 'tun',
    
    # === n 声母 ===
    'na', 'ne', 'nai', 'nei', 'nao', 'nou', 'nan', 'nen', 'nang', 'neng', 'nong',
    'ni', 'nie', 'niao', 'niu', 'nian', 'nin', 'niang', 'ning',
    'nu', 'nuo', 'nuan',
    'nv', 'nve',
    
    # === l 声母 ===
    'la', 'le', 'lai', 'lei', 'lao', 'lou', 'lan', 'lang', 'leng', 'long',
    'li', 'lia', 'lie', 'liao', 'liu', 'lian', 'lin', 'liang', 'ling',
    'lu', 'luo', 'luan', 'lun',
    'lv', 'lve',
    
    # === g 声母 ===
    'ga', 'ge', 'gai', 'gei', 'gao', 'gou', 'gan', 'gen', 'gang', 'geng', 'gong',
    'gu', 'gua', 'guo', 'guai', 'gui', 'guan', 'gun', 'guang',
    
    # === k 声母 ===
    'ka', 'ke', 'kai', 'kei', 'kao', 'kou', 'kan', 'ken', 'kang', 'keng', 'kong',
    'ku', 'kua', 'kuo', 'kuai', 'kui', 'kuan', 'kun', 'kuang',
    
    # === h 声母 ===
    'ha', 'he', 'hai', 'hei', 'hao', 'hou', 'han', 'hen', 'hang', 'heng', 'hong',
    'hu', 'hua', 'huo', 'huai', 'hui', 'huan', 'hun', 'huang',
    
    # === j 声母 ===
    'ji', 'jia', 'jie', 'jiao', 'jiu', 'jian', 'jin', 'jiang', 'jing', 'jiong',
    'ju', 'jue', 'juan', 'jun',
    
    # === q 声母 ===
    'qi', 'qia', 'qie', 'qiao', 'qiu', 'qian', 'qin', 'qiang', 'qing', 'qiong',
    'qu', 'que', 'quan', 'qun',
    
    # === x 声母 ===
    'xi', 'xia', 'xie', 'xiao', 'xiu', 'xian', 'xin', 'xiang', 'xing', 'xiong',
    'xu', 'xue', 'xuan', 'xun',
    
    # === zh 声母 ===
    'zha', 'zhe', 'zhi', 'zhai', 'zhei', 'zhao', 'zhou', 
    'zhan', 'zhen', 'zhang', 'zheng', 'zhong',
    'zhu', 'zhua', 'zhuo', 'zhuai', 'zhui', 'zhuan', 'zhun', 'zhuang',
    
    # === ch 声母 ===
    'cha', 'che', 'chi', 'chai', 'chao', 'chou',
    'chan', 'chen', 'chang', 'cheng', 'chong',
    'chu', 'chua', 'chuo', 'chuai', 'chui', 'chuan', 'chun', 'chuang',
    
    # === sh 声母 ===
    'sha', 'she', 'shi', 'shai', 'shei', 'shao', 'shou',
    'shan', 'shen', 'shang', 'sheng',
    'shu', 'shua', 'shuo', 'shuai', 'shui', 'shuan', 'shun', 'shuang',
    
    # === r 声母 ===
    'ran', 're', 'ri', 'rao', 'rou', 'ren', 'rang', 'reng', 'rong',
    'ru', 'rua', 'ruo', 'rui', 'ruan', 'run',
    
    # === z 声母 ===
    'za', 'ze', 'zi', 'zai', 'zei', 'zao', 'zou', 'zan', 'zen', 'zang', 'zeng', 'zong',
    'zu', 'zuo', 'zui', 'zuan', 'zun',
    
    # === c 声母 ===
    'ca', 'ce', 'ci', 'cai', 'cao', 'cou', 'can', 'cen', 'cang', 'ceng', 'cong',
    'cu', 'cuo', 'cui', 'cuan', 'cun',
    
    # === s 声母 ===
    'sa', 'se', 'si', 'sai', 'sao', 'sou', 'san', 'sen', 'sang', 'seng', 'song',
    'su', 'suo', 'sui', 'suan', 'sun',
}


# ============================================================
# 声母和韵母分解
# ============================================================

INITIALS: Set[str] = {
    'b', 'p', 'm', 'f',
    'd', 't', 'n', 'l',
    'g', 'k', 'h',
    'j', 'q', 'x',
    'zh', 'ch', 'sh', 'r',
    'z', 'c', 's',
    'y', 'w',  # 零声母辅助
}

FINALS: Set[str] = {
    # 单韵母
    'a', 'o', 'e', 'i', 'u', 'v',
    # 复韵母
    'ai', 'ei', 'ao', 'ou',
    'ia', 'ie', 'iao', 'iu', 'iou',
    'ua', 'uo', 'uai', 'ui', 'uei',
    've',
    # 鼻韵母
    'an', 'en', 'in', 'un', 'vn',
    'ang', 'eng', 'ing', 'ong',
    'ian', 'iang', 'iong',
    'uan', 'uang', 'ueng',
    'van',
    # 特殊
    'er',
}


# ============================================================
# 拼音工具类
# ============================================================

class PinyinUtils:
    """拼音处理工具"""
    
    @staticmethod
    def is_valid_pinyin(py: str) -> bool:
        """检查是否为有效拼音"""
        return py.lower() in VALID_PINYINS
    
    @staticmethod
    def get_initial(py: str) -> str:
        """获取声母"""
        py = py.lower()
        # 双字母声母优先
        if len(py) >= 2:
            two = py[:2]
            if two in ('zh', 'ch', 'sh'):
                return two
        # 单字母声母
        if py and py[0] in 'bpmfdtnlgkhjqxrzcsyw':
            return py[0]
        return ''
    
    @staticmethod
    def get_final(py: str) -> str:
        """获取韵母"""
        initial = PinyinUtils.get_initial(py)
        final = py[len(initial):]
        # 处理 ü 的变体
        if initial in ('j', 'q', 'x', 'y') and final.startswith('u'):
            final = 'v' + final[1:]
        return final
    
    @staticmethod
    def split_pinyin(py: str) -> Tuple[str, str]:
        """拆分为声母+韵母"""
        initial = PinyinUtils.get_initial(py)
        final = PinyinUtils.get_final(py)
        return initial, final
    
    @staticmethod
    def normalize(py: str) -> str:
        """
        规范化拼音
        - 转小写
        - ü -> v
        - 去除声调数字
        """
        py = py.lower().strip()
        # ü 变体处理
        py = py.replace('ü', 'v').replace('u:', 'v')
        # 去除声调数字
        py = ''.join(c for c in py if not c.isdigit())
        return py
    
    @staticmethod
    def get_all_prefixes() -> Dict[str, List[str]]:
        """
        获取所有拼音前缀到完整拼音的映射
        用于切分时的前缀匹配
        """
        prefix_map: Dict[str, List[str]] = {}
        for py in VALID_PINYINS:
            for i in range(1, len(py) + 1):
                prefix = py[:i]
                if prefix not in prefix_map:
                    prefix_map[prefix] = []
                prefix_map[prefix].append(py)
        return prefix_map
    
    @staticmethod
    def get_max_pinyin_len() -> int:
        """获取最长拼音长度"""
        return max(len(py) for py in VALID_PINYINS)


# 预计算前缀映射
PINYIN_PREFIX_MAP = PinyinUtils.get_all_prefixes()
MAX_PINYIN_LEN = PinyinUtils.get_max_pinyin_len()
