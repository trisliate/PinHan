#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
转换全国高校SQL数据为词库文件

从 iscraft/university-list-of-china 的 SQL 文件提取高校名称，
按省份分类生成词库文件。
"""

import re
import os
from collections import defaultdict

SQL_FILE = "data/university.sql"
OUTPUT_DIR = "data/custom"

# 省份排序（按地理位置）
PROVINCE_ORDER = [
    "北京", "天津", "河北", "山西", "内蒙古",
    "辽宁", "吉林", "黑龙江",
    "上海", "江苏", "浙江", "安徽", "福建", "江西", "山东",
    "河南", "湖北", "湖南", "广东", "广西", "海南",
    "重庆", "四川", "贵州", "云南", "西藏",
    "陕西", "甘肃", "青海", "宁夏", "新疆",
    "香港", "澳门", "台湾"
]


def parse_sql():
    """解析 SQL 文件，提取高校数据"""
    with open(SQL_FILE, "r", encoding="utf-8") as f:
        content = f.read()
    
    # 匹配 INSERT 语句中的数据
    # 格式: (id, 'name', 'administration', 'area', 'location', 'levels', 'url', 'attr')
    pattern = r"\((\d+),\s*'([^']+)',\s*'([^']*)',\s*'([^']+)',\s*'([^']*)',\s*'([^']*)',\s*'([^']*)',\s*'([^']*)'\)"
    
    matches = re.findall(pattern, content)
    
    # 按省份分组
    provinces = defaultdict(list)
    
    for match in matches:
        id_, name, administration, area, location, levels, url, attr = match
        provinces[area].append({
            "name": name,
            "administration": administration,
            "location": location,
            "levels": levels,
            "attr": attr
        })
    
    return provinces


def generate_txt_files(provinces):
    """生成按省份分类的词库文件"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 合并所有高校到一个文件
    all_schools = []
    total_count = 0
    
    for province in PROVINCE_ORDER:
        if province not in provinces:
            continue
        
        schools = provinces[province]
        
        # 去重（按名称）
        seen = set()
        unique_schools = []
        for school in schools:
            if school["name"] not in seen:
                seen.add(school["name"])
                unique_schools.append(school)
        
        all_schools.append(f"\n# {province} ({len(unique_schools)}所)")
        total_count += len(unique_schools)
        
        # 按层次排序：本科 > 专科
        schools_sorted = sorted(unique_schools, key=lambda x: (
            0 if x["levels"] == "本科" else 1,
            x["name"]
        ))
        
        for school in schools_sorted:
            all_schools.append(school["name"])
    
    # 写入单个文件
    output_file = os.path.join(OUTPUT_DIR, "schools.txt")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# 全国高等学校名单\n")
        f.write("# 数据来源: 教育部全国高等学校名单\n")
        f.write("# 格式: 每行一个学校名称，自动生成拼音\n")
        f.write("\n".join(all_schools))
    
    print(f"已生成: {output_file}")
    
    return len(provinces), total_count


def main():
    print("=" * 60)
    print("转换全国高校数据")
    print("=" * 60)
    
    print(f"\n读取: {SQL_FILE}")
    provinces = parse_sql()
    
    print(f"\n统计:")
    total = 0
    for province in PROVINCE_ORDER:
        if province in provinces:
            count = len(provinces[province])
            total += count
            print(f"  {province}: {count}所")
    
    print(f"\n总计: {len(provinces)}个省份, {total}所高校")
    
    print("\n生成词库文件...")
    province_count, school_count = generate_txt_files(provinces)
    
    print("\n" + "=" * 60)
    print(f"完成! 共 {school_count} 所高校")
    print("=" * 60)


if __name__ == "__main__":
    main()
