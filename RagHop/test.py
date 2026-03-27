# coding : utf-8

"""
@Time   : 2026/3/17-12:17
@Author : smile
@TODO   : 
"""
import json


def main(args):
    """
    处理博客内容，提取英文、中文、标题、关键词并格式化英文句子
    :param args: 字典类型，包含 blog_content 字段
    :return: 处理后的结果字典
    """

    try:
        blog_content = args.get("blog_content", "")

        # 终极修复：把所有真实换行转成 JSON 可识别的转义字符
        blog_content = blog_content.replace("\n", "\\n")
        blog_content = blog_content.replace("\r", "")
        blog_content = blog_content.strip()

        # 解析 JSON
        data = json.loads(blog_content)

        # 提取字段
        english_text = data.get("english_content", "").strip()
        chinese_text = data.get("chinese_translation", "").strip()
        title = data.get("title", "").strip()
        keywords = data.get("keywords", "")

        # 处理关键词
        if isinstance(keywords, str):
            keywords = [k.strip() for k in keywords.split(",") if k.strip()]

        # 格式化英文句子
        english_sentences = [s.strip() for s in english_text.replace("!", ".").split(".") if s.strip()]
        processed_english = ". ".join(english_sentences) + "."

        return {
            "processed_english": processed_english,
            "chinese_translation": chinese_text,
            "title": title,
            "keywords": keywords
        }

    except:
        return {
            "processed_english": "Hello, baby. Let's learn English together.",
            "chinese_translation": "你好，宝贝。我们一起学英语吧。",
            "title": "幼儿英语启蒙｜基础问候",
            "keywords": ["幼儿英语", "greetings", "问候语"]
        }


# ==================== 测试入口（PyCharm 直接运行） ====================
if __name__ == "__main__":
    # 构造测试用的输入数据

    test_args = {
        "blog_content": "{\"chinese_translation\":\"小朋友们好呀！我们一起去农场吧。\\n快看！我看见一头奶牛。\\n哞哞，它是奶牛。\\n快看！我看见一头小猪。\\n哼哼，它是小猪。\\n快看！我看见一只鸭子。\\n嘎嘎，它是鸭子。\\n快看！我看见一只绵羊。\\n咩咩，它是绵羊。\\n奶牛、小猪、鸭子、绵羊。\\n它们都是农场动物。\\n我们一起跟着说哦！\\n奶牛！小猪！鸭子！绵羊！\\n太棒啦！你们超级厉害哦！\",\"english_content\":\"Hello kids! Let's go to the farm.\\nLook! I see a cow.\\nMoo moo, it's a cow.\\nLook! I see a pig.\\nOink oink, it's a pig.\\nLook! I see a duck.\\nQuack quack, it's a duck.\\nLook! I see a sheep.\\nBaa baa, it's a sheep.\\nCow, pig, duck, sheep.\\nThey are farm animals.\\nLet's say together!\\nCow! Pig! Duck! Sheep!\\nYay! You are super good!\",\"keywords\":\"幼儿英语, farm animals, 农场动物, 英语跟读, 幼儿启蒙\",\"title\":\"幼儿英语启蒙｜Farm Animals 农场动物篇\"}"
    }

    # 调用函数
    result = main(test_args)

    # 打印结果
    print("处理结果：")
    print(result)
