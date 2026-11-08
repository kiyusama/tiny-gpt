# 文字を数値に、数値を文字に変換する
class CharTokenizer:
    def __init__(self, chars):
        self.chars = chars

    def encode(self, text):
        ids = []
        for ch in text:
            ids.append(self.chars.index(ch))
        return ids

    def decode(self, ids):
        text = ""
        for i in ids:
            text += self.chars[i]
        return text
