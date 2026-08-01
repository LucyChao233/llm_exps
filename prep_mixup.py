"""Mixup / EDA 文本增强: 对稀疏类正例做同义词替换/随机插入/随机交换。
生成新的 train CSV,训练时用新文件。
"""
import csv, random, os, re

LABELS = ['admiration','amusement','anger','annoyance','approval','caring','confusion','curiosity','desire','disappointment','disapproval','disgust','embarrassment','excitement','fear','gratitude','grief','joy','love','nervousness','optimism','pride','realization','relief','remorse','sadness','surprise','neutral']

BASE = '/data2/yangzhichuan_workdir/small_workdir/emotion_project/data'
random.seed(42)

# 简单同义词表 (GoEmotions 常见词)
SYNONYMS = {
    'happy': ['glad', 'joyful', 'delighted', 'pleased'],
    'sad': ['unhappy', 'sorrowful', 'down', 'depressed'],
    'angry': ['mad', 'furious', 'irritated', 'enraged'],
    'love': ['adore', 'cherish', 'fond of', 'devoted to'],
    'good': ['great', 'nice', 'wonderful', 'excellent'],
    'bad': ['terrible', 'awful', 'horrible', 'poor'],
    'feel': ['sense', 'experience', 'perceive'],
    'really': ['truly', 'very', 'extremely', 'genuinely'],
    'like': ['enjoy', 'appreciate', 'fond of'],
    'want': ['desire', 'wish', 'need', 'crave'],
    'think': ['believe', 'consider', 'reckon', 'imagine'],
    'know': ['understand', 'realize', 'recognize'],
    'make': ['create', 'cause', 'produce', 'generate'],
    'get': ['obtain', 'receive', 'acquire'],
    'say': ['state', 'mention', 'express', 'tell'],
    'go': ['leave', 'depart', 'head', 'move'],
    'see': ['notice', 'observe', 'spot', 'view'],
    'come': ['arrive', 'approach', 'appear'],
    'time': ['moment', 'period', 'occasion'],
    'people': ['folks', 'individuals', 'persons'],
    'way': ['method', 'manner', 'path', 'approach'],
    'day': ['morning', 'afternoon', 'date'],
    'thing': ['item', 'object', 'matter', 'stuff'],
    'man': ['guy', 'gentleman', 'person', 'dude'],
    'woman': ['lady', 'girl', 'female'],
    'child': ['kid', 'youngster', 'offspring'],
    'world': ['earth', 'planet', 'globe'],
    'life': ['existence', 'living', 'being'],
    'hand': ['palm', 'fist'],
    'part': ['portion', 'segment', 'piece'],
    'place': ['location', 'spot', 'area', 'site'],
    'case': ['instance', 'situation', 'example'],
    'week': ['seven days', 'fortnight'],
    'company': ['firm', 'business', 'corporation'],
    'system': ['framework', 'structure', 'network'],
    'program': ['initiative', 'plan', 'project'],
    'question': ['query', 'inquiry', 'doubt'],
    'work': ['job', 'task', 'labor', 'effort'],
    'government': ['administration', 'authorities', 'regime'],
    'number': ['figure', 'amount', 'quantity'],
    'night': ['evening', 'darkness', 'midnight'],
    'point': ['aspect', 'detail', 'element'],
    'home': ['house', 'residence', 'dwelling'],
    'water': ['liquid', 'H2O', 'fluid'],
    'room': ['chamber', 'space', 'area'],
    'mother': ['mom', 'mama', 'parent'],
    'area': ['region', 'zone', 'district'],
    'money': ['cash', 'funds', 'currency'],
    'story': ['tale', 'narrative', 'account'],
    'fact': ['truth', 'reality', 'actuality'],
    'month': ['thirty days', 'four weeks'],
    'lot': ['bunch', 'plenty', 'many'],
    'right': ['correct', 'proper', 'appropriate'],
    'study': ['research', 'examine', 'analyze'],
    'book': ['volume', 'novel', 'text'],
    'eye': ['gaze', 'vision', 'sight'],
    'job': ['position', 'occupation', 'career'],
    'word': ['term', 'expression', 'phrase'],
    'business': ['enterprise', 'trade', 'commerce'],
    'issue': ['problem', 'matter', 'concern'],
    'side': ['aspect', 'facet', 'edge'],
    'kind': ['type', 'sort', 'variety'],
    'head': ['leader', 'chief', 'director'],
    'house': ['home', 'residence', 'dwelling'],
    'service': ['assistance', 'help', 'support'],
    'friend': ['buddy', 'pal', 'companion', 'mate'],
    'father': ['dad', 'papa', 'parent'],
    'power': ['authority', 'control', 'influence'],
    'hour': ['sixty minutes', 'period'],
    'game': ['match', 'competition', 'contest'],
    'line': ['row', 'queue', 'sequence'],
    'end': ['finish', 'conclusion', 'termination'],
    'member': ['participant', 'associate'],
    'law': ['regulation', 'rule', 'statute'],
    'car': ['vehicle', 'automobile', 'auto'],
    'city': ['town', 'metropolis', 'municipality'],
    'community': ['neighborhood', 'society', 'group'],
    'name': ['title', 'designation', 'label'],
    'president': ['leader', 'chief', 'head'],
    'team': ['group', 'squad', 'crew'],
    'minute': ['moment', 'instant', 'second'],
    'idea': ['concept', 'thought', 'notion'],
    'body': ['physique', 'figure', 'form'],
    'information': ['data', 'details', 'intel'],
    'back': ['rear', 'return', 'behind'],
    'parent': ['guardian', 'caretaker', 'mom/dad'],
    'face': ['countenance', 'expression', 'visage'],
    'others': ['people', 'individuals', 'folks'],
    'level': ['degree', 'grade', 'tier'],
    'office': ['workplace', 'bureau', 'agency'],
    'door': ['entrance', 'gateway', 'portal'],
    'health': ['wellness', 'fitness', 'well-being'],
    'person': ['individual', 'human', 'soul'],
    'art': ['craft', 'creativity', 'artwork'],
    'war': ['conflict', 'battle', 'combat'],
    'history': ['past', 'chronicle', 'record'],
    'party': ['celebration', 'gathering', 'event'],
    'result': ['outcome', 'consequence', 'effect'],
    'change': ['alteration', 'modification', 'shift'],
    'morning': ['dawn', 'sunrise', 'forenoon'],
    'reason': ['cause', 'motive', 'explanation'],
    'research': ['investigation', 'study', 'exploration'],
    'girl': ['female', 'lass', 'young woman'],
    'guy': ['man', 'dude', 'fellow', 'bloke'],
    'moment': ['instant', 'second', 'minute'],
    'air': ['atmosphere', 'breeze', 'wind'],
    'teacher': ['instructor', 'educator', 'professor'],
    'force': ['strength', 'power', 'might'],
    'education': ['learning', 'schooling', 'instruction'],
}

def eda_augment(text, n_aug=2):
    """简单EDA: 同义词替换 + 随机交换"""
    words = text.split()
    if len(words) < 3:
        return [text] * n_aug
    augmented = []
    for _ in range(n_aug):
        aug = list(words)
        # 同义词替换 1~2 个词
        replaceable = [(i, w.lower().strip('.,!?')) for i, w in enumerate(aug) if w.lower().strip('.,!?') in SYNONYMS]
        if replaceable:
            n_rep = min(2, len(replaceable))
            for idx, w in random.sample(replaceable, n_rep):
                syns = SYNONYMS[w]
                aug[idx] = random.choice(syns)
        # 随机交换 2 对词
        if len(aug) >= 4:
            for _ in range(2):
                i, j = random.sample(range(len(aug)), 2)
                aug[i], aug[j] = aug[j], aug[i]
        augmented.append(' '.join(aug))
    return augmented

# 加载 train CSV
header = None
rows = []
with open(f'{BASE}/go_emotions_train.csv', encoding='utf-8') as f:
    r = csv.DictReader(f)
    header = r.fieldnames
    for row in r:
        rows.append(row)

# 对稀疏类正例做增强
SPARSE = ['grief','pride','relief','nervousness','embarrassment']
aug_rows = []
for row in rows:
    for c in SPARSE:
        if row[c] == '1':
            aug_texts = eda_augment(row['text'], n_aug=2)
            for t in aug_texts:
                new_row = dict(row)
                new_row['text'] = t
                aug_rows.append(new_row)

all_rows = rows + aug_rows
print(f'Original: {len(rows)}, Augmented: {len(aug_rows)}, Total: {len(all_rows)}')

with open(f'{BASE}/go_emotions_train_mixup.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=header)
    w.writeheader()
    w.writerows(all_rows)
print('saved to go_emotions_train_mixup.csv')
