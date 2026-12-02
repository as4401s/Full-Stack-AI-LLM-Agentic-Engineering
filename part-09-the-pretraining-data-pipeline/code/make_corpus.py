"""make_corpus.py - write the two invented text collections this lesson cleans.

What it does
    1. data/mini_web.jsonl - a small invented "web crawl" of 76 pages. It is built on purpose to contain what a real crawl contains:
       clean articles, pages wrapped in menus and cookie banners, exact copies, near copies (one word changed), spam, pages with
       almost no text, pages in other languages, and pages that show an email address or a phone number.
    2. data/clinical_notes.jsonl - 60 invented CareDesk clinic notes (names, birth dates, record numbers, phones and emails are all
       made up) with 4 copied notes and 3 near copies, for the domain-data part of the lesson.
    3. data/patient_names.txt - the invented names used in the notes (the scrubber uses this list to find names).

What it needs
    Only the Python standard library. The result is the same on every run (a fixed random seed).

What to expect
    Run:  python make_corpus.py
    It prints how many pages of each kind it wrote. Every page is fictional and written for practice only: the web pages describe
    animals in simple words, the notes describe invented patients, and every email address uses the reserved example.org domain.
"""
import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SEED = 42

# --------------------------------------------------------------------------------------------------------------------------------
# 30 invented animal fact sheets: (name, where it lives, what it eats, its size, how it behaves, its young, a fun fact)
# --------------------------------------------------------------------------------------------------------------------------------
ANIMALS = [
    ("red fox", "in forests, fields and even towns across much of the northern world", "eats mice, birds, insects, berries and fallen fruit",
     "It is about the size of a small dog, with a long bushy tail.", "Foxes hunt mostly at dusk and at night, listening for small animals under the grass.",
     "A mother fox raises her young, called kits, in a burrow called a den.", "A fox can find a mouse under the snow and pounce on it by diving in nose first."),
    ("emperor penguin", "on the ice around Antarctica", "eats fish, squid and small shellfish",
     "It is the tallest and heaviest of all penguins.", "Emperor penguins huddle together in large groups to keep warm in the freezing wind.",
     "After the egg is laid, the father keeps it warm on his feet while the mother goes to sea to feed.", "A penguin swims fast by using its wings like flippers."),
    ("African elephant", "in the grasslands and forests of Africa", "eats grass, leaves, bark and fruit for many hours each day",
     "It is the largest animal that lives on land.", "Elephants live in family groups led by an older female.",
     "A calf can stand soon after birth and stays close to its mother for years.", "An elephant uses its trunk to smell, to drink, to lift food and to greet other elephants."),
    ("honey bee", "in hives, often in hollow trees or in boxes kept by beekeepers", "feeds on nectar and pollen from flowers",
     "A worker bee is smaller than a grape.", "Bees share the place of good flowers by dancing inside the hive.",
     "The queen lays the eggs, and the young grow up in small wax cells.", "To fill one jar with honey, the bees of a hive visit a very large number of flowers."),
    ("blue whale", "in oceans all over the world", "eats tiny shrimp-like animals called krill in great numbers",
     "It is the largest animal known to have ever lived.", "Blue whales travel long distances between feeding waters and breeding waters.",
     "A calf drinks its mother's milk and grows very quickly in its first year.", "Its heart is among the biggest hearts of any animal."),
    ("monarch butterfly", "in meadows and gardens across North America", "starts as a caterpillar that eats milkweed leaves and later sips nectar",
     "Its wings are orange with black veins and white dots.", "Each autumn many monarchs fly south to warmer forests, a trip of thousands of kilometres.",
     "A female lays tiny eggs on milkweed, and the caterpillars hatch after a few days.", "Inside its chrysalis, a caterpillar changes completely and comes out as a butterfly."),
    ("camel", "in the hot deserts of Africa and Asia", "eats thorny plants, dry grass and leaves",
     "It has one hump that stores fat for times when food is scarce.", "Camels can walk for days across sand while carrying heavy loads.",
     "A calf can walk within hours of its birth.", "Long eyelashes and nostrils that close protect its eyes and nose from blowing sand."),
    ("polar bear", "on the sea ice and coasts around the Arctic Ocean", "hunts seals, waiting beside breathing holes in the ice",
     "It is the largest predator that lives on land.", "A thick layer of fat and dense fur keep the polar bear warm.",
     "Mothers dig snow dens, where the cubs are born in winter.", "Its skin is black under the fur that looks white."),
    ("octopus", "on rocky reefs and on the sea floor", "eats crabs, shrimp and clams",
     "It has eight arms covered with suckers.", "Its soft body can squeeze through a gap about the size of its hard beak.",
     "A mother guards her eggs until they hatch.", "An octopus has three hearts and blue blood."),
    ("koala", "in the eucalyptus forests of eastern Australia", "eats the leaves of eucalyptus trees",
     "It is a furry animal with a big round nose and fluffy ears.", "Koalas sleep for most of the day and climb among the branches in the evening.",
     "A baby koala, called a joey, grows in its mother's pouch for about six months.", "The fingerprints of a koala look so much like human ones that they are hard to tell apart under a microscope."),
    ("giant panda", "in the bamboo forests of the mountains of central China", "eats mostly bamboo for many hours each day",
     "It has thick fur with black and white patches.", "Pandas spend most of their day eating and resting.",
     "A newborn panda is tiny, pink and much smaller than its mother.", "A panda holds bamboo with a special wrist bone that works like a thumb."),
    ("gray wolf", "in the forests, mountains and tundra of the northern world", "hunts deer, elk and other large animals together as a pack",
     "It looks like a large dog with long legs.", "Wolves live in packs that are led by a parent pair.",
     "Pups are born in a den and are cared for by the whole pack.", "The howl of a wolf can carry far across the quiet land."),
    ("tiger", "in the forests and grasslands of Asia", "hunts deer and wild pigs",
     "It is the largest of the big cats.", "Tigers hunt alone, moving quietly and attacking from behind.",
     "Cubs stay with their mother for about two years.", "Each tiger has its own stripe pattern, like a fingerprint."),
    ("sea otter", "in the cold coastal waters of the northern Pacific Ocean", "eats sea urchins, crabs and clams",
     "It has the thickest fur of any animal, and the fur keeps it warm.", "Otters float on their backs while they eat.",
     "A mother carries her pup on her belly in the water.", "An otter uses a rock as a tool to crack open shells."),
    ("hummingbird", "in the gardens and forests of the Americas", "feeds on flower nectar and tiny insects",
     "It is among the smallest birds in the world.", "Its wings beat so fast that they make a humming sound.",
     "The female builds a tiny cup-shaped nest and lays small eggs.", "A hummingbird can hover in the air and even fly backwards."),
    ("green sea turtle", "in the warm seas around the world", "eats small animals when young and sea grass and algae when grown",
     "Its shell can be about one metre long.", "Turtles travel long distances between feeding places and nesting beaches.",
     "A female comes ashore at night to lay her eggs in the sand.", "The temperature of the sand decides whether the baby turtles are male or female."),
    ("snow leopard", "in the high, cold mountains of Central Asia", "hunts wild sheep and goats",
     "Its thick, pale fur has dark spots that blend into the rocks.", "A long tail helps it keep its balance on steep slopes.",
     "Cubs are born in a rocky den.", "It can leap across gaps many times longer than its own body."),
    ("kangaroo", "in the grasslands and open woodland of Australia", "eats grass and other plants",
     "It has strong back legs and a long tail.", "Kangaroos hop to travel quickly and use the tail for balance.",
     "A newborn joey is tiny and crawls into its mother's pouch.", "Kangaroos can hop faster than most people can ride a bicycle."),
    ("barn owl", "in barns, forests and open farmland on most continents", "eats mice, voles and other small animals",
     "Its pale, heart-shaped face collects sound like a dish.", "Barn owls hunt at night and find their prey by listening.",
     "The female lays several eggs, and the chicks hatch one after another.", "Soft feathers make the flight of an owl very quiet."),
    ("bottlenose dolphin", "in the warm and mild seas of the world", "eats fish and squid",
     "It has a smooth grey body and a curved mouth that looks like a smile.", "Dolphins live in groups called pods and talk with clicks and whistles.",
     "A calf is born tail first and swims beside its mother at once.", "A dolphin uses the echoes of its clicks to find fish in dark water."),
    ("hedgehog", "in the gardens, hedges and woods of Europe", "eats beetles, worms and slugs",
     "Its back is covered with thousands of sharp spines.", "A hedgehog rolls into a ball when it feels danger.",
     "Babies are born with soft spines under the skin, and the spines harden soon after.", "In winter, many hedgehogs sleep in a nest of leaves until spring."),
    ("giraffe", "in the grasslands and open woods of Africa", "eats leaves from tall trees, especially acacia trees",
     "It is the tallest animal on Earth.", "Giraffes reach the high branches with a long, dark tongue.",
     "A baby giraffe stands up within an hour of its birth.", "A giraffe has the same number of neck bones as a human, just much longer ones."),
    ("little brown bat", "in caves, barns and forests", "eats insects such as moths and mosquitoes",
     "It is a mammal that flies with wings made of skin stretched over long fingers.", "Bats hunt at night and find insects by listening to echoes.",
     "A mother bat usually has one pup a year and feeds it milk.", "A single bat can eat many insects in one night."),
    ("leaf-cutter ant", "in the warm forests of the Americas", "carries leaf pieces underground to grow a fungus, and eats the fungus",
     "A worker ant is smaller than a fingernail.", "Colonies have a queen, workers and soldiers, and each group has its own job.",
     "The queen lays eggs that grow into larvae and then into adults.", "A leaf-cutter ant can carry a piece of leaf much heavier than itself."),
    ("red-eyed tree frog", "in the rainforests of Central America", "eats insects such as crickets and flies",
     "It has bright green skin, red eyes and orange feet.", "By day it sleeps on a leaf with its eyes closed and its feet tucked under its body.",
     "Females lay eggs on leaves above ponds, and the tadpoles drop into the water when they hatch.", "Its sticky toes grip the smooth surface of leaves."),
    ("flamingo", "in the shallow lakes and lagoons of Africa, Asia, Europe and the Americas", "filters tiny shrimp and algae from the water with its beak",
     "It stands on long thin legs and has a curved neck.", "Flamingos live in huge flocks and often stand on one leg.",
     "Parents feed their chick a red milk that is made in their throats.", "The pink colour comes from the food that the flamingo eats."),
    ("cheetah", "in the open grasslands of Africa", "hunts gazelles and other quick animals",
     "It has a slim body, long legs and black marks on its face that look like tear lines.", "A cheetah sprints in short bursts and then needs a rest.",
     "Cubs have a fluffy grey mane on their backs that fades as they grow.", "It is the fastest land animal over short distances."),
    ("beaver", "beside the rivers and lakes of North America and Europe", "eats bark, twigs and water plants",
     "It has a flat tail and large orange front teeth.", "Beavers build dams from sticks and mud, and the dams make ponds.",
     "Kits are born in a lodge that has an entrance under the water.", "The teeth of a beaver keep growing, and gnawing wood wears them down."),
    ("Atlantic salmon", "in the rivers and in the sea of the northern world", "eats insects when young and fish and krill at sea",
     "It has a silver body that shines in the water.", "Salmon hatch in a river, swim to the sea, and return to the river to lay eggs.",
     "The female digs a nest in the gravel of the riverbed.", "A salmon finds its home river by smell."),
    ("chameleon", "in the forests and bushes of Africa and Madagascar", "eats insects caught with a long, sticky tongue",
     "It has a curled tail and eyes that move separately.", "Chameleons move slowly and sway like a leaf in the wind.",
     "The female lays her eggs in a hole in the ground.", "Its colour changes with its mood and with the temperature."),
]

CLOSERS = [
    "Learning how the {name} lives helps us understand the web of nature around us.",
    "Many people enjoy watching the {name}, and careful watching is a good way to learn more about it.",
    "Scientists study the {name} to find out how animals fit into the places where they live.",
    "If you would like to know more about the {name}, a library or a nature centre is a good place to start.",
]

# a short author line with contact details (all invented; the domain example.org is reserved for examples)
AUTHORS = [
    ("Anna Meier", "anna.meier@example.org", "+49 30 5550123"),
    ("Jonas Weber", "jonas.weber@example.org", "030 5550177"),
    ("Mia Fischer", "mia.fischer@example.org", "+49 151 5550142"),
    ("Paul Wagner", "paul.wagner@example.org", "+49 30 5550165"),
]

NAV_LINES = ["Home", "About us", "Shop", "Contact", "Blog", "Log in", "Sign up", "Menu", "Search", "Share on social media"]
COOKIE_LINES = ["We use cookies to give you the best experience. By using this site you accept our cookie policy.",
                "This website uses cookies. Read our privacy policy to learn more."]
FOOTER_LINES = ["Copyright 2026 Nature Pages, all rights reserved", "Terms of use | Privacy policy | Imprint", "Follow us on social media",
                "Enable JavaScript to see all the features of this page.", "Related posts", "Subscribe to our newsletter"]
AD_LINES = ["BUY NOW", "Special offer today", "Click here", "Advertisement", "Sponsored content"]


def article_text(index, with_author=None, change_word=False):
    """The body of one animal article. `change_word` swaps the middle word for "also" (for a near copy); `with_author` adds a contact line."""
    name, where, eats, size, behaviour, young, fun = ANIMALS[index]
    sentences = [f"The {name} lives {where}.", f"It {eats}.", size, behaviour, young, fun, CLOSERS[index % len(CLOSERS)].format(name=name)]
    text = " ".join(sentences)
    if change_word:                       # a near copy: exactly one word differs from the original
        words = text.split(" ")
        words[len(words) // 2] = "also"
        text = " ".join(words)
    if with_author:
        who, email, phone = with_author
        text += f" Written by {who}. Questions? Write to {email} or call {phone}."
    return text


def wrapped_page(rng, body, near_copy=False):
    """Put a body into a page frame: menu, cookie banner, ads, footer. A near copy gets a different frame."""
    top = rng.sample(NAV_LINES, 5)
    lines = list(top) + [rng.choice(COOKIE_LINES), "Accept all", "Advertisement" if not near_copy else "Sponsored content"]
    # the body is split into paragraphs of 2 or 3 sentences with an ad line in between
    sentences = body.split(". ")
    sentences = [s if s.endswith(".") else s + "." for s in sentences]
    paragraphs = [" ".join(sentences[i:i + 3]) for i in range(0, len(sentences), 3)]
    for k, p in enumerate(paragraphs):
        lines.append(p)
        if k < len(paragraphs) - 1:
            lines.append(rng.choice(AD_LINES))
    lines += rng.sample(FOOTER_LINES, 3)
    return "\n".join(lines)


def spam_pages(rng):
    """14 low-quality pages: keyword stuffing, symbol soup, repeated lines and pages with almost no text."""
    pages = []
    words = ["cheap", "watches", "buy", "online", "best", "price", "discount", "free", "shipping", "deal"]
    for k in range(5):                    # keyword stuffing: the same few words again and again
        pages.append(("keywords", " ".join(rng.choice(words) for _ in range(120)) + "."))
    for k in range(3):                    # symbol soup: hash tags, ellipses, bullets
        pages.append(("symbols", "\n".join(f"#sale{rng.randint(1, 99)} ... #win ... #free ... *** >>> $$$ ..." for _ in range(12))))
    for k in range(3):                    # a few lines copied again and again
        line = f"Click here to read more about the {rng.choice(words)} offer."
        pages.append(("repeated lines", "\n".join([line] * 14 + ["Thank you for visiting our page today with great pleasure."])))
    for k in range(3):                    # almost no text
        pages.append(("too short", rng.choice(["Coming soon.", "Page not found.", "Under construction, please visit again later."])))
    return pages


FOREIGN = {
    "German": ["Der {x} lebt in der Natur und sucht jeden Tag nach Futter.", "Er ist ein sehr interessantes Tier, das viele Menschen gerne beobachten.",
               "Die Jungen bleiben lange bei der Mutter und lernen von ihr, was sie für das Leben brauchen.",
               "Im Winter ruht der {x} oft und spart seine Kraft für den Frühling.", "Wenn man den {x} sehen möchte, muss man früh am Morgen leise sein.",
               "Forscher untersuchen das Verhalten des {x} schon seit vielen Jahren und lernen immer mehr dazu.",
               "Auch Kinder können viel über den {x} lernen, wenn sie ein Buch lesen oder in den Wald gehen."],
    "French": ["Le {x} vit dans la nature et cherche chaque jour de la nourriture.", "C'est un animal très intéressant que beaucoup de gens aiment observer.",
               "Les petits restent longtemps avec leur mère et apprennent d'elle ce dont ils ont besoin pour vivre.",
               "En hiver, le {x} se repose souvent et garde ses forces pour le printemps.", "Pour voir le {x}, il faut être silencieux et se lever tôt le matin.",
               "Les chercheurs étudient le comportement du {x} depuis de nombreuses années et apprennent toujours plus.",
               "Les enfants peuvent aussi apprendre beaucoup sur le {x} en lisant un livre ou en se promenant dans la forêt."],
    "Spanish": ["El {x} vive en la naturaleza y busca comida todos los días.", "Es un animal muy interesante que a mucha gente le gusta observar.",
                "Las crías se quedan mucho tiempo con la madre y aprenden de ella lo que necesitan para vivir.",
                "En invierno, el {x} descansa a menudo y guarda sus fuerzas para la primavera.", "Para ver al {x}, hay que estar en silencio y levantarse temprano por la mañana.",
                "Los investigadores estudian el comportamiento del {x} desde hace muchos años y aprenden cada vez más.",
                "Los niños también pueden aprender mucho sobre el {x} si leen un libro o pasean por el bosque."],
}
FOREIGN_ANIMALS = {"German": ["Fuchs", "Igel", "Biber", "Uhu", "Luchs", "Dachs"], "French": ["renard", "hérisson", "castor", "hibou"],
                   "Spanish": ["zorro", "erizo", "castor", "búho"]}


def foreign_pages():
    """14 pages in German (6), French (4) and Spanish (4), built from simple sentences."""
    pages = []
    for language, animals in FOREIGN_ANIMALS.items():
        for a in animals:
            pages.append((language, " ".join(s.format(x=a) for s in FOREIGN[language])))
    return pages


def build_mini_web():
    """Return the 76 pages as a list of dicts {id, url, kind, text}. `kind` is only a label for the lesson; no stage reads it."""
    rng = random.Random(SEED)
    pages = []

    def add(kind, text):
        pages.append(dict(id=f"page{len(pages) + 1:03d}", url=f"https://pages{len(pages) + 1:03d}.example.org/article", kind=kind, text=text))

    author_for = {4: AUTHORS[0], 5: AUTHORS[1], 6: AUTHORS[2], 7: AUTHORS[3], 20: AUTHORS[0], 21: AUTHORS[1], 22: AUTHORS[2], 23: AUTHORS[3]}
    for i in range(12):                                    # 12 clean articles
        add("clean article", article_text(i, author_for.get(i)))
    for i in range(12, 30):                                # 18 articles inside a page frame
        add("page with menus and banners", wrapped_page(rng, article_text(i, author_for.get(i))))
    for i in range(10):                                    # 10 exact copies of clean articles
        add("exact copy", article_text(i, author_for.get(i)))
    for i in range(12, 20):                                # 8 near copies of framed articles (one word changed, another frame)
        add("near copy", wrapped_page(rng, article_text(i, author_for.get(i), change_word=True), near_copy=True))
    for kind, text in spam_pages(rng):
        add("spam: " + kind, text)
    for language, text in foreign_pages():
        add("other language: " + language, text)
    order = list(range(len(pages)))
    rng.shuffle(order)                                     # a crawl has no tidy order
    return [dict(pages[i], id=f"page{n + 1:03d}", url=f"https://pages{n + 1:03d}.example.org/article") for n, i in enumerate(order)]


# --------------------------------------------------------------------------------------------------------------------------------
# invented clinic notes
# --------------------------------------------------------------------------------------------------------------------------------
FIRST = ["Mara", "Jonas", "Lena", "Tobias", "Sofia", "Elias", "Nora", "Felix", "Clara", "Anton", "Greta", "Moritz", "Ida", "Leon", "Hanna"]
LAST = ["Lindqvist", "Brandt", "Hartmann", "Kessler", "Vogel", "Neumann", "Sommer", "Albrecht", "Engel", "Roth"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
REASONS = [
    "to move a check-up for blood pressure", "about a repeat prescription for an asthma inhaler", "to ask about results of a blood test",
    "about a sore knee after a fall", "to book a flu vaccination", "about a skin rash that has lasted a week",
    "to ask about a referral to a heart specialist", "about trouble sleeping for three weeks", "to report mild dizziness in the mornings",
    "about a follow-up visit after a small operation", "to ask whether a travel vaccine is needed", "about headaches that come in the afternoon",
]
PLANS = [
    "The nurse booked a visit and asked the patient to bring a list of current medicines.",
    "The doctor will review the file and call back within two days.",
    "The front desk sent a reminder and offered a morning appointment.",
    "The patient will measure blood pressure at home each morning and note the numbers.",
    "The pharmacy was asked to prepare the repeat prescription for pick-up.",
    "The nurse explained the steps of the visit and answered the questions of the patient.",
]


def build_clinical_notes():
    """Return (notes, names). 53 different notes + 4 exact copies + 3 near copies = 60 notes, and the list of invented names."""
    rng = random.Random(SEED + 1)
    names, notes = [], []
    pairs = [(f, l) for f in FIRST for l in LAST]
    rng.shuffle(pairs)
    for n in range(53):
        first, last = pairs[n]
        name = f"{first} {last}"
        names.append(name)
        day, month, year = rng.randint(1, 28), rng.choice(MONTHS), rng.randint(1948, 2004)
        visit_day, visit_month = rng.randint(1, 28), rng.choice(MONTHS[:11])
        record = f"MRN-{rng.randint(100000, 999999)}"
        phone = f"+49 30 {rng.randint(5550000, 5559999)}"
        email = f"{first.lower()}.{last.lower()}@example.org"
        text = (f"Patient {name} (born {day} {month} {year}, record {record}) called on {visit_day} {visit_month} 2026 {rng.choice(REASONS)}. "
                f"Contact: {email} or {phone}. {rng.choice(PLANS)}")
        notes.append(dict(id=f"note{n + 1:03d}", kind="note", text=text))
    for k in range(4):                                     # a note copied twice by the filing system
        src = notes[k * 7]
        notes.append(dict(id=f"note{len(notes) + 1:03d}", kind="exact copy", text=src["text"]))
    for k in range(3):                                     # the same note with the visit day changed by one
        src = notes[3 + k * 9]
        old_day = src["text"].split(" called on ")[1].split(" ")[0]
        new_text = src["text"].replace(f" called on {old_day} ", f" called on {int(old_day) % 28 + 1} ", 1)
        notes.append(dict(id=f"note{len(notes) + 1:03d}", kind="near copy", text=new_text))
    order = list(range(len(notes)))
    rng.shuffle(order)
    notes = [dict(notes[i], id=f"note{n + 1:03d}") for n, i in enumerate(order)]
    return notes, names


def write_jsonl(path, rows):
    """Write one JSON object per line."""
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    DATA_DIR.mkdir(exist_ok=True)
    web = build_mini_web()
    write_jsonl(DATA_DIR / "mini_web.jsonl", web)
    notes, names = build_clinical_notes()
    write_jsonl(DATA_DIR / "clinical_notes.jsonl", notes)
    (DATA_DIR / "patient_names.txt").write_text("\n".join(sorted(set(names))) + "\n", encoding="utf-8")
    from collections import Counter
    print(f"mini_web.jsonl: {len(web)} pages")
    for kind, n in sorted(Counter(p["kind"].split(":")[0] for p in web).items()):
        print(f"  {kind}: {n}")
    print(f"clinical_notes.jsonl: {len(notes)} notes ({Counter(n['kind'] for n in notes)})")
    print(f"patient_names.txt: {len(set(names))} invented names")


if __name__ == "__main__":
    main()
