import re
import unicodedata

def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text) # ajeeb unicode chars normal karo
    text = text.replace(" ", " ") # non-breaking space hatao
    text = re.sub(r"-\n(\w)", r"\1", text) # line pe tute words jodo
    text = re.sub(r"[ \t]+", " ", text) # extra spaces hatao
    text = re.sub(r" *\n *", "\n", text) # line ke aage-peeche spaces hatao
    text = re.sub(r"\n{3,}", "\n\n", text) # 2 se zyada blank lines hatao
    return text.strip()


if __name__ == "__main__":
    # gande text pe test karo
    s = "Credit  under-\nwriting   “rules”\n\n\n\nPage 2"
    print(repr(s))
    print(repr(clean_text(s)))