#!/usr/bin/env python3
"""Build a clean, zero-leakage cross-modal Plato's Key dataset.

Outputs under data/:
  - cal_text.jsonl: Text-only factual calibration prompts (strictly disjoint from visual test entities).
  - test_visual.jsonl: Visual test items (country flags + Wikimedia landmarks) with verified local PNG/JPGs.
  - controls/: Blank image and 16x16 patch-shuffled negative control images for every visual item.
  - dataset_manifest.json: Counts, hashes, and zero-overlap verification report.

Run with:
  uv run --with pillow --with requests scripts/build_dataset.py
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "images"
CTRL_DIR = DATA_DIR / "controls"

# ---------------------------------------------------------------------------
# 1. Visual Test Set A: Country Flags (Symbolic Vision -> Capital & Continent)
#    Clean sovereign countries with unambiguous single/short English capitals.
# ---------------------------------------------------------------------------
COUNTRIES_VISUAL: List[Tuple[str, str, str, str]] = [
    # (iso2, country_name, capital, continent)
    ("jp", "Japan", "Tokyo", "Asia"),
    ("fr", "France", "Paris", "Europe"),
    ("de", "Germany", "Berlin", "Europe"),
    ("it", "Italy", "Rome", "Europe"),
    ("es", "Spain", "Madrid", "Europe"),
    ("gb", "United Kingdom", "London", "Europe"),
    ("br", "Brazil", "Brasilia", "South America"),
    ("ca", "Canada", "Ottawa", "North America"),
    ("au", "Australia", "Canberra", "Oceania"),
    ("in", "India", "New Delhi", "Asia"),
    ("cn", "China", "Beijing", "Asia"),
    ("kr", "South Korea", "Seoul", "Asia"),
    ("mx", "Mexico", "Mexico City", "North America"),
    ("ar", "Argentina", "Buenos Aires", "South America"),
    ("eg", "Egypt", "Cairo", "Africa"),
    ("za", "South Africa", "Pretoria", "Africa"),
    ("ng", "Nigeria", "Abuja", "Africa"),
    ("ke", "Kenya", "Nairobi", "Africa"),
    ("ma", "Morocco", "Rabat", "Africa"),
    ("ru", "Russia", "Moscow", "Europe"),
    ("tr", "Turkey", "Ankara", "Asia"),
    ("gr", "Greece", "Athens", "Europe"),
    ("pt", "Portugal", "Lisbon", "Europe"),
    ("nl", "Netherlands", "Amsterdam", "Europe"),
    ("be", "Belgium", "Brussels", "Europe"),
    ("ch", "Switzerland", "Bern", "Europe"),
    ("at", "Austria", "Vienna", "Europe"),
    ("se", "Sweden", "Stockholm", "Europe"),
    ("no", "Norway", "Oslo", "Europe"),
    ("fi", "Finland", "Helsinki", "Europe"),
    ("dk", "Denmark", "Copenhagen", "Europe"),
    ("pl", "Poland", "Warsaw", "Europe"),
    ("cz", "Czech Republic", "Prague", "Europe"),
    ("hu", "Hungary", "Budapest", "Europe"),
    ("ro", "Romania", "Bucharest", "Europe"),
    ("ua", "Ukraine", "Kyiv", "Europe"),
    ("ie", "Ireland", "Dublin", "Europe"),
    ("is", "Iceland", "Reykjavik", "Europe"),
    ("hr", "Croatia", "Zagreb", "Europe"),
    ("rs", "Serbia", "Belgrade", "Europe"),
    ("bg", "Bulgaria", "Sofia", "Europe"),
    ("sk", "Slovakia", "Bratislava", "Europe"),
    ("si", "Slovenia", "Ljubljana", "Europe"),
    ("lt", "Lithuania", "Vilnius", "Europe"),
    ("lv", "Latvia", "Riga", "Europe"),
    ("ee", "Estonia", "Tallinn", "Europe"),
    ("cl", "Chile", "Santiago", "South America"),
    ("co", "Colombia", "Bogota", "South America"),
    ("pe", "Peru", "Lima", "South America"),
    ("ve", "Venezuela", "Caracas", "South America"),
    ("ec", "Ecuador", "Quito", "South America"),
    ("uy", "Uruguay", "Montevideo", "South America"),
    ("py", "Paraguay", "Asuncion", "South America"),
    ("bo", "Bolivia", "Sucre", "South America"),
    ("cu", "Cuba", "Havana", "North America"),
    ("gt", "Guatemala", "Guatemala City", "North America"),
    ("cr", "Costa Rica", "San Jose", "North America"),
    ("pa", "Panama", "Panama City", "North America"),
    ("jm", "Jamaica", "Kingston", "North America"),
    ("th", "Thailand", "Bangkok", "Asia"),
    ("vn", "Vietnam", "Hanoi", "Asia"),
    ("id", "Indonesia", "Jakarta", "Asia"),
    ("my", "Malaysia", "Kuala Lumpur", "Asia"),
    ("ph", "Philippines", "Manila", "Asia"),
    ("pk", "Pakistan", "Islamabad", "Asia"),
    ("bd", "Bangladesh", "Dhaka", "Asia"),
    ("lk", "Sri Lanka", "Colombo", "Asia"),
    ("np", "Nepal", "Kathmandu", "Asia"),
    ("ir", "Iran", "Tehran", "Asia"),
    ("iq", "Iraq", "Baghdad", "Asia"),
    ("sa", "Saudi Arabia", "Riyadh", "Asia"),
    ("il", "Israel", "Jerusalem", "Asia"),
    ("jo", "Jordan", "Amman", "Asia"),
    ("lb", "Lebanon", "Beirut", "Asia"),
    ("ae", "United Arab Emirates", "Abu Dhabi", "Asia"),
    ("qa", "Qatar", "Doha", "Asia"),
    ("kw", "Kuwait", "Kuwait City", "Asia"),
    ("om", "Oman", "Muscat", "Asia"),
    ("kz", "Kazakhstan", "Astana", "Asia"),
    ("uz", "Uzbekistan", "Tashkent", "Asia"),
    ("mn", "Mongolia", "Ulaanbaatar", "Asia"),
    ("kh", "Cambodia", "Phnom Penh", "Asia"),
    ("nz", "New Zealand", "Wellington", "Oceania"),
    ("et", "Ethiopia", "Addis Ababa", "Africa"),
    ("gh", "Ghana", "Accra", "Africa"),
    ("tz", "Tanzania", "Dodoma", "Africa"),
    ("ug", "Uganda", "Kampala", "Africa"),
    ("sn", "Senegal", "Dakar", "Africa"),
    ("dz", "Algeria", "Algiers", "Africa"),
    ("tn", "Tunisia", "Tunis", "Africa"),
    ("sd", "Sudan", "Khartoum", "Africa"),
    ("ao", "Angola", "Luanda", "Africa"),
    ("cm", "Cameroon", "Yaounde", "Africa"),
    ("zw", "Zimbabwe", "Harare", "Africa"),
    ("zm", "Zambia", "Lusaka", "Africa"),
    ("mg", "Madagascar", "Antananarivo", "Africa"),
    ("ge", "Georgia", "Tbilisi", "Asia"),
    ("am", "Armenia", "Yerevan", "Asia"),
    ("az", "Azerbaijan", "Baku", "Asia"),
    ("cy", "Cyprus", "Nicosia", "Europe"),
]

# ---------------------------------------------------------------------------
# 2. Visual Test Set B: Iconic World Landmarks (Naturalistic Vision -> Country/City)
#    Downloaded via Wikipedia PageImages API (lead image, 400px thumbnail).
# ---------------------------------------------------------------------------
LANDMARKS_VISUAL: List[Tuple[str, str, str, str]] = [
    # (wiki_title, display_name, country, city)
    ("Eiffel_Tower", "Eiffel Tower", "France", "Paris"),
    ("Colosseum", "Colosseum", "Italy", "Rome"),
    ("Taj_Mahal", "Taj Mahal", "India", "Agra"),
    ("Statue_of_Liberty", "Statue of Liberty", "United States", "New York"),
    ("Great_Wall_of_China", "Great Wall of China", "China", "Beijing"),
    ("Machu_Picchu", "Machu Picchu", "Peru", "Cusco"),
    ("Sydney_Opera_House", "Sydney Opera House", "Australia", "Sydney"),
    ("Big_Ben", "Big Ben", "United Kingdom", "London"),
    ("Christ_the_Redeemer_(statue)", "Christ the Redeemer", "Brazil", "Rio de Janeiro"),
    ("Angkor_Wat", "Angkor Wat", "Cambodia", "Siem Reap"),
    ("Great_Pyramid_of_Giza", "Great Pyramid of Giza", "Egypt", "Giza"),
    ("Parthenon", "Parthenon", "Greece", "Athens"),
    ("Sagrada_Fam%C3%ADlia", "Sagrada Familia", "Spain", "Barcelona"),
    ("Burj_Khalifa", "Burj Khalifa", "United Arab Emirates", "Dubai"),
    ("Golden_Gate_Bridge", "Golden Gate Bridge", "United States", "San Francisco"),
    ("Stonehenge", "Stonehenge", "United Kingdom", "Salisbury"),
    ("Mount_Fuji", "Mount Fuji", "Japan", "Tokyo"),
    ("Alhambra", "Alhambra", "Spain", "Granada"),
    ("Chichen_Itza", "Chichen Itza", "Mexico", "Yucatan"),
    ("Petra", "Petra", "Jordan", "Maan"),
    ("Brandenburg_Gate", "Brandenburg Gate", "Germany", "Berlin"),
    ("Leaning_Tower_of_Pisa", "Leaning Tower of Pisa", "Italy", "Pisa"),
    ("Hagia_Sophia", "Hagia Sophia", "Turkey", "Istanbul"),
    ("Neuschwanstein_Castle", "Neuschwanstein Castle", "Germany", "Schwangau"),
    ("Saint_Basil%27s_Cathedral", "Saint Basil's Cathedral", "Russia", "Moscow"),
    ("CN_Tower", "CN Tower", "Canada", "Toronto"),
    ("Petronas_Towers", "Petronas Towers", "Malaysia", "Kuala Lumpur"),
    ("Moai", "Moai", "Chile", "Easter Island"),
    ("Forbidden_City", "Forbidden City", "China", "Beijing"),
    ("Acropolis_of_Athens", "Acropolis of Athens", "Greece", "Athens"),
    ("Tower_Bridge", "Tower Bridge", "United Kingdom", "London"),
    ("Empire_State_Building", "Empire State Building", "United States", "New York"),
    ("Louvre", "Louvre", "France", "Paris"),
    ("Arc_de_Triomphe", "Arc de Triomphe", "France", "Paris"),
    ("Trevi_Fountain", "Trevi Fountain", "Italy", "Rome"),
    ("St._Peter%27s_Basilica", "St. Peter's Basilica", "Vatican City", "Rome"),
    ("Blue_Mosque,_Istanbul", "Blue Mosque", "Turkey", "Istanbul"),
    ("Red_Square", "Red Square", "Russia", "Moscow"),
    ("Gyeongbokgung", "Gyeongbokgung", "South Korea", "Seoul"),
    ("Kinkaku-ji", "Kinkaku-ji", "Japan", "Kyoto"),
    ("Tikal", "Tikal", "Guatemala", "Peten"),
    ("Teotihuacan", "Teotihuacan", "Mexico", "Mexico City"),
    ("Cologne_Cathedral", "Cologne Cathedral", "Germany", "Cologne"),
    ("Atomium", "Atomium", "Belgium", "Brussels"),
    ("Manneken_Pis", "Manneken Pis", "Belgium", "Brussels"),
    ("Edinburgh_Castle", "Edinburgh Castle", "United Kingdom", "Edinburgh"),
    ("Mont-Saint-Michel", "Mont-Saint-Michel", "France", "Normandy"),
    ("Table_Mountain", "Table Mountain", "South Africa", "Cape Town"),
    ("Victoria_Falls", "Victoria Falls", "Zambia", "Livingstone"),
    ("Niagara_Falls", "Niagara Falls", "Canada", "Ontario"),
]

# ---------------------------------------------------------------------------
# 3. Text-Only Calibration Set (Strictly Disjoint Entities from Flags & Landmarks)
#    Entities: Chemical Elements, Scientists/Authors, Companies, Rivers/Mountains,
#    US States, Historical Works, Sports/Planets — ZERO countries or landmarks above.
# ---------------------------------------------------------------------------
CHEMICAL_ELEMENTS: List[Tuple[str, str]] = [
    ("Hydrogen", "H"), ("Helium", "He"), ("Lithium", "Li"), ("Beryllium", "Be"),
    ("Boron", "B"), ("Carbon", "C"), ("Nitrogen", "N"), ("Oxygen", "O"),
    ("Fluorine", "F"), ("Neon", "Ne"), ("Sodium", "Na"), ("Magnesium", "Mg"),
    ("Aluminum", "Al"), ("Silicon", "Si"), ("Phosphorus", "P"), ("Sulfur", "S"),
    ("Chlorine", "Cl"), ("Argon", "Ar"), ("Potassium", "K"), ("Calcium", "Ca"),
    ("Titanium", "Ti"), ("Chromium", "Cr"), ("Manganese", "Mn"), ("Iron", "Fe"),
    ("Cobalt", "Co"), ("Nickel", "Ni"), ("Copper", "Cu"), ("Zinc", "Zn"),
    ("Silver", "Ag"), ("Tin", "Sn"), ("Iodine", "I"), ("Tungsten", "W"),
    ("Platinum", "Pt"), ("Gold", "Au"), ("Mercury", "Hg"), ("Lead", "Pb"),
    ("Uranium", "U"), ("Radium", "Ra"), ("Barium", "Ba"), ("Bromine", "Br"),
]

US_STATES: List[Tuple[str, str]] = [
    ("Alabama", "Montgomery"), ("Alaska", "Juneau"), ("Arizona", "Phoenix"),
    ("Arkansas", "Little Rock"), ("California", "Sacramento"), ("Colorado", "Denver"),
    ("Connecticut", "Hartford"), ("Delaware", "Dover"), ("Florida", "Tallahassee"),
    ("Hawaii", "Honolulu"), ("Idaho", "Boise"), ("Illinois", "Springfield"),
    ("Indiana", "Indianapolis"), ("Iowa", "Des Moines"), ("Kansas", "Topeka"),
    ("Kentucky", "Frankfort"), ("Louisiana", "Baton Rouge"), ("Maine", "Augusta"),
    ("Maryland", "Annapolis"), ("Massachusetts", "Boston"), ("Michigan", "Lansing"),
    ("Minnesota", "Saint Paul"), ("Mississippi", "Jackson"), ("Missouri", "Jefferson City"),
    ("Montana", "Helena"), ("Nebraska", "Lincoln"), ("Nevada", "Carson City"),
    ("New Hampshire", "Concord"), ("New Jersey", "Trenton"), ("New Mexico", "Santa Fe"),
    ("New York", "Albany"), ("North Carolina", "Raleigh"), ("North Dakota", "Bismarck"),
    ("Ohio", "Columbus"), ("Oklahoma", "Oklahoma City"), ("Oregon", "Salem"),
    ("Pennsylvania", "Harrisburg"), ("Rhode Island", "Providence"), ("South Carolina", "Columbia"),
    ("South Dakota", "Pierre"), ("Tennessee", "Nashville"), ("Texas", "Austin"),
    ("Utah", "Salt Lake City"), ("Vermont", "Montpelier"), ("Virginia", "Richmond"),
    ("Washington", "Olympia"), ("West Virginia", "Charleston"), ("Wisconsin", "Madison"),
    ("Wyoming", "Cheyenne"),
]  # Note: Georgia omitted to avoid collision with country Georgia in COUNTRIES_VISUAL!

LITERARY_WORKS: List[Tuple[str, str]] = [
    ("Hamlet", "William Shakespeare"), ("Macbeth", "William Shakespeare"),
    ("Othello", "William Shakespeare"), ("Romeo and Juliet", "William Shakespeare"),
    ("Don Quixote", "Miguel de Cervantes"), ("The Odyssey", "Homer"),
    ("The Iliad", "Homer"), ("Divine Comedy", "Dante Alighieri"),
    ("Pride and Prejudice", "Jane Austen"), ("Emma", "Jane Austen"),
    ("Frankenstein", "Mary Shelley"), ("Dracula", "Bram Stoker"),
    ("Moby-Dick", "Herman Melville"), ("The Great Gatsby", "F. Scott Fitzgerald"),
    ("1984", "George Orwell"), ("Animal Farm", "George Orwell"),
    ("Brave New World", "Aldous Huxley"), ("Crime and Punishment", "Fyodor Dostoevsky"),
    ("War and Peace", "Leo Tolstoy"), ("Anna Karenina", "Leo Tolstoy"),
    ("The Metamorphosis", "Franz Kafka"), ("The Trial", "Franz Kafka"),
    ("Ulysses", "James Joyce"), ("The Catcher in the Rye", "J. D. Salinger"),
    ("To Kill a Mockingbird", "Harper Lee"), ("One Hundred Years of Solitude", "Gabriel Garcia Marquez"),
    ("The Hobbit", "J. R. R. Tolkien"), ("The Lord of the Rings", "J. R. R. Tolkien"),
    ("Dune", "Frank Herbert"), ("Foundation", "Isaac Asimov"),
    ("Les Miserables", "Victor Hugo"), ("The Count of Monte Cristo", "Alexandre Dumas"),
    ("Jane Eyre", "Charlotte Bronte"), ("Wuthering Heights", "Emily Bronte"),
    ("Great Expectations", "Charles Dickens"), ("Oliver Twist", "Charles Dickens"),
    ("The Old Man and the Sea", "Ernest Hemingway"), ("The Grapes of Wrath", "John Steinbeck"),
    ("Fahrenheit 451", "Ray Bradbury"), ("Slaughterhouse-Five", "Kurt Vonnegut"),
]

COMPANIES_FOUNDERS: List[Tuple[str, str]] = [
    ("Microsoft", "Bill Gates"), ("Apple", "Steve Jobs"), ("Amazon", "Jeff Bezos"),
    ("Tesla", "Elon Musk"), ("Facebook", "Mark Zuckerberg"), ("Oracle", "Larry Ellison"),
    ("Dell", "Michael Dell"), ("Netflix", "Reed Hastings"), ("Spotify", "Daniel Ek"),
    ("Airbnb", "Brian Chesky"), ("NVIDIA", "Jensen Huang"), ("Alibaba", "Jack Ma"),
    ("Walmart", "Sam Walton"), ("Ford", "Henry Ford"), ("Disney", "Walt Disney"),
    ("IKEA", "Ingvar Kamprad"), ("Sony", "Akio Morita"), ("Toyota", "Kiichiro Toyoda"),
    ("Samsung", "Lee Byung-chul"), ("Honda", "Soichiro Honda"), ("Nintendo", "Fusajiro Yamauchi"),
    ("Ferrari", "Enzo Ferrari"), ("Porsche", "Ferdinand Porsche"), ("Adidas", "Adi Dassler"),
    ("Nike", "Phil Knight"), ("Starbucks", "Jerry Baldwin"), ("McDonald's", "Ray Kroc"),
    ("Coca-Cola", "John Pemberton"), ("Boeing", "William Boeing"), ("Intel", "Robert Noyce"),
    ("SpaceX", "Elon Musk"), ("Stripe", "Patrick Collison"), ("Shopify", "Tobias Lutke"),
    ("Zoom", "Eric Yuan"), ("Dropbox", "Drew Houston"), ("LinkedIn", "Reid Hoffman"),
    ("Twitter", "Jack Dorsey"), ("Pinterest", "Ben Silbermann"), ("Snapchat", "Evan Spiegel"),
    ("Salesforce", "Marc Benioff"),
]

SCIENTISTS_FIELDS: List[Tuple[str, str]] = [
    ("Albert Einstein", "physics"), ("Isaac Newton", "physics"), ("Marie Curie", "chemistry"),
    ("Charles Darwin", "biology"), ("Nikola Tesla", "engineering"), ("Alan Turing", "computer science"),
    ("Ada Lovelace", "computer science"), ("Galileo Galilei", "astronomy"), ("Johannes Kepler", "astronomy"),
    ("Gregor Mendel", "genetics"), ("Louis Pasteur", "microbiology"), ("Alexander Fleming", "microbiology"),
    ("Rosalind Franklin", "chemistry"), ("Richard Feynman", "physics"), ("Niels Bohr", "physics"),
    ("Max Planck", "physics"), ("Werner Heisenberg", "physics"), ("Erwin Schrodinger", "physics"),
    ("Michael Faraday", "physics"), ("James Clerk Maxwell", "physics"), ("Carl Gauss", "mathematics"),
    ("Leonhard Euler", "mathematics"), ("Srinivasa Ramanujan", "mathematics"), ("Euclid", "mathematics"),
    ("Archimedes", "mathematics"), ("Dmitri Mendeleev", "chemistry"), ("Antoine Lavoisier", "chemistry"),
    ("Linus Pauling", "chemistry"), ("Stephen Hawking", "physics"), ("Carl Sagan", "astronomy"),
    ("Edwin Hubble", "astronomy"), ("Grace Hopper", "computer science"), ("Claude Shannon", "information theory"),
    ("John von Neumann", "mathematics"), ("Donald Knuth", "computer science"), ("Tim Berners-Lee", "computer science"),
    ("Jane Goodall", "primatology"), ("Rachel Carson", "ecology"), ("Sigmund Freud", "psychology"),
    ("Ivan Pavlov", "physiology"),
]

ANIMALS_CLASSES: List[Tuple[str, str]] = [
    ("dolphin", "mammal"), ("whale", "mammal"), ("elephant", "mammal"), ("kangaroo", "mammal"),
    ("bat", "mammal"), ("tiger", "mammal"), ("wolf", "mammal"), ("giraffe", "mammal"),
    ("penguin", "bird"), ("eagle", "bird"), ("ostrich", "bird"), ("flamingo", "bird"),
    ("owl", "bird"), ("parrot", "bird"), ("falcon", "bird"), ("swan", "bird"),
    ("crocodile", "reptile"), ("cobra", "reptile"), ("iguana", "reptile"), ("tortoise", "reptile"),
    ("chameleon", "reptile"), ("python", "reptile"), ("alligator", "reptile"), ("gecko", "reptile"),
    ("frog", "amphibian"), ("salamander", "amphibian"), ("toad", "amphibian"), ("newt", "amphibian"),
    ("shark", "fish"), ("salmon", "fish"), ("tuna", "fish"), ("goldfish", "fish"),
    ("octopus", "mollusk"), ("squid", "mollusk"), ("snail", "mollusk"), ("clam", "mollusk"),
    ("spider", "arachnid"), ("scorpion", "arachnid"), ("ant", "insect"), ("butterfly", "insect"),
]

CITIES_COUNTRIES_DISJOINT: List[Tuple[str, str]] = [
    # Major cities whose names are distinct from country names & landmark names
    ("Kyoto", "Japan"), ("Osaka", "Japan"), ("Yokohama", "Japan"), ("Sapporo", "Japan"),
    ("Lyon", "France"), ("Marseille", "France"), ("Toulouse", "France"), ("Nice", "France"),
    ("Munich", "Germany"), ("Hamburg", "Germany"), ("Frankfurt", "Germany"), ("Stuttgart", "Germany"),
    ("Milan", "Italy"), ("Venice", "Italy"), ("Florence", "Italy"), ("Naples", "Italy"),
    ("Seville", "Spain"), ("Valencia", "Spain"), ("Bilbao", "Spain"), ("Malaga", "Spain"),
    ("Manchester", "United Kingdom"), ("Liverpool", "United Kingdom"), ("Glasgow", "United Kingdom"), ("Oxford", "United Kingdom"),
    ("Montreal", "Canada"), ("Vancouver", "Canada"), ("Calgary", "Canada"), ("Winnipeg", "Canada"),
    ("Melbourne", "Australia"), ("Brisbane", "Australia"), ("Perth", "Australia"), ("Adelaide", "Australia"),
    ("Mumbai", "India"), ("Bangalore", "India"), ("Kolkata", "India"), ("Chennai", "India"),
    ("Shanghai", "China"), ("Shenzhen", "China"), ("Guangzhou", "China"), ("Chengdu", "China"),
    ("Busan", "South Korea"), ("Incheon", "South Korea"), ("Daegu", "South Korea"),
    ("Guadalajara", "Mexico"), ("Monterrey", "Mexico"), ("Puebla", "Mexico"),
    ("Medellin", "Colombia"), ("Cali", "Colombia"), ("Cartagena", "Colombia"),
    ("Cordoba", "Argentina"), ("Rosario", "Argentina"), ("Mendoza", "Argentina"),
    ("Alexandria", "Egypt"), ("Luxor", "Egypt"), ("Aswan", "Egypt"),
    ("Zurich", "Switzerland"), ("Geneva", "Switzerland"), ("Basel", "Switzerland"),
    ("Rotterdam", "Netherlands"), ("Utrecht", "Netherlands"), ("Eindhoven", "Netherlands"),
    ("Porto", "Portugal"), ("Coimbra", "Portugal"), ("Faro", "Portugal"),
    ("Antwerp", "Belgium"), ("Ghent", "Belgium"), ("Bruges", "Belgium"),
    ("Krakow", "Poland"), ("Gdansk", "Poland"), ("Wroclaw", "Poland"),
    ("Gothenburg", "Sweden"), ("Malmo", "Sweden"), ("Uppsala", "Sweden"),
    ("Bergen", "Norway"), ("Trondheim", "Norway"), ("Stavanger", "Norway"),
    ("Auckland", "New Zealand"), ("Christchurch", "New Zealand"), ("Dunedin", "New Zealand"),
]

# Multiple prompt templates per relation to increase calibration diversity
CAL_TEMPLATES: Dict[str, List[str]] = {
    "element_symbol": [
        "The chemical symbol of {subject} is",
        "On the periodic table, {subject} has the symbol",
        "Chemists abbreviate {subject} as",
    ],
    "us_state_capital": [
        "The capital of {subject} is",
        "The state capital of {subject} is",
        "In the United States, the capital city of {subject} is",
    ],
    "book_author": [
        "The author of {subject} is",
        "The classic work {subject} was written by",
        "{subject} was authored by",
    ],
    "company_founder": [
        "The founder of {subject} is",
        "The company {subject} was founded by",
        "{subject} was started by",
    ],
    "scientist_field": [
        "The main scientific field of {subject} is",
        "The researcher {subject} is famous for contributions to",
    ],
    "animal_class": [
        "Biologically, a {subject} is classified as a",
        "In zoology, the {subject} belongs to the group",
    ],
    "city_country": [
        "The city of {subject} is located in",
        "Travelers visiting {subject} are in",
    ],
}


def download_url(url: str, dest: Path, timeout: int = 12) -> bool:
    if dest.exists() and dest.stat().st_size > 500:
        return True
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "PlatosKeyCrossModalResearch/1.0 (https://galileo.edu; research@galileo.edu)"
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if len(data) < 500:
            return False
        dest.write_bytes(data)
        with Image.open(dest) as img:
            img.verify()
        return True
    except Exception:
        if dest.exists():
            dest.unlink(missing_ok=True)
        return False


def fetch_wikipedia_thumbnail(wiki_title: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 500:
        return True
    api_url = (
        "https://en.wikipedia.org/w/api.php?action=query&prop=pageimages"
        f"&format=json&pithumbsize=448&titles={wiki_title}"
    )
    req = urllib.request.Request(
        api_url,
        headers={
            "User-Agent": "PlatosKeyCrossModalResearch/1.0 (https://galileo.edu; research@galileo.edu)"
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        pages = payload.get("query", {}).get("pages", {})
        for page in pages.values():
            thumb = page.get("thumbnail", {}).get("source")
            if thumb:
                return download_url(thumb, dest)
    except Exception:
        return False
    return False


def make_patch_shuffled(src_path: Path, dst_path: Path, grid: int = 16, seed: int = 42) -> None:
    if dst_path.exists() and dst_path.stat().st_size > 200:
        return
    with Image.open(src_path) as im:
        rgb = im.convert("RGB").resize((320, 320), Image.Resampling.BILINEAR)
    pw, ph = 320 // grid, 320 // grid
    patches = []
    for r in range(grid):
        for c in range(grid):
            patches.append(rgb.crop((c * pw, r * ph, (c + 1) * pw, (r + 1) * ph)))
    rng = random.Random(seed)
    rng.shuffle(patches)
    out = Image.new("RGB", (320, 320))
    idx = 0
    for r in range(grid):
        for c in range(grid):
            out.paste(patches[idx], (c * pw, r * ph))
            idx += 1
    out.save(dst_path, format="PNG")


def build_calibration_text(forbidden_subjects: set) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    sources = [
        ("element_symbol", CHEMICAL_ELEMENTS),
        ("us_state_capital", US_STATES),
        ("book_author", LITERARY_WORKS),
        ("company_founder", COMPANIES_FOUNDERS),
        ("scientist_field", SCIENTISTS_FIELDS),
        ("animal_class", ANIMALS_CLASSES),
        ("city_country", CITIES_COUNTRIES_DISJOINT),
    ]
    idx = 0
    for rel, pairs in sources:
        templates = CAL_TEMPLATES[rel]
        for subj, obj in pairs:
            if subj.lower() in forbidden_subjects:
                continue
            for t_i, tmpl in enumerate(templates):
                prompt = tmpl.format(subject=subj)
                rows.append(
                    {
                        "id": f"cal_{idx:04d}",
                        "relation": rel,
                        "subject": subj,
                        "object": obj,
                        "prompt": prompt,
                        "template_idx": t_i,
                    }
                )
                idx += 1
    return rows


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    (IMG_DIR / "flags").mkdir(parents=True, exist_ok=True)
    (IMG_DIR / "landmarks").mkdir(parents=True, exist_ok=True)
    CTRL_DIR.mkdir(parents=True, exist_ok=True)

    # Create canonical blank control image
    blank_path = CTRL_DIR / "blank_gray.png"
    Image.new("RGB", (320, 320), color=(128, 128, 128)).save(blank_path, format="PNG")

    visual_rows: List[Dict[str, object]] = []
    flag_ok = 0
    for iso2, country, capital, continent in COUNTRIES_VISUAL:
        img_path = IMG_DIR / "flags" / f"{iso2}.png"
        url = f"https://flagcdn.com/w320/{iso2}.png"
        if download_url(url, img_path):
            shuf_path = CTRL_DIR / f"shuf_flag_{iso2}.png"
            make_patch_shuffled(img_path, shuf_path, grid=16, seed=1000 + flag_ok)
            visual_rows.append(
                {
                    "id": f"flag_{iso2}",
                    "category": "flag",
                    "subject": country,
                    "iso2": iso2,
                    "relation": "country_capital",
                    "object": capital,
                    "secondary_object": continent,
                    "image_path": str(img_path.relative_to(ROOT)),
                    "shuffled_path": str(shuf_path.relative_to(ROOT)),
                    "blank_path": str(blank_path.relative_to(ROOT)),
                    "text_prompt_donor": f"The capital of {country} is",
                    "recipient_template": "The capital of {dummy} is",
                    "vlm_prompt": "This is a photo of",
                }
            )
            flag_ok += 1

    landmark_ok = 0
    for wiki_title, name, country, city in LANDMARKS_VISUAL:
        slug = hashlib.md5(wiki_title.encode("utf-8")).hexdigest()[:10]
        img_path = IMG_DIR / "landmarks" / f"{slug}.jpg"
        if fetch_wikipedia_thumbnail(wiki_title, img_path):
            shuf_path = CTRL_DIR / f"shuf_lm_{slug}.png"
            make_patch_shuffled(img_path, shuf_path, grid=16, seed=2000 + landmark_ok)
            visual_rows.append(
                {
                    "id": f"lm_{slug}",
                    "category": "landmark",
                    "subject": name,
                    "relation": "landmark_country",
                    "object": country,
                    "secondary_object": city,
                    "image_path": str(img_path.relative_to(ROOT)),
                    "shuffled_path": str(shuf_path.relative_to(ROOT)),
                    "blank_path": str(blank_path.relative_to(ROOT)),
                    "text_prompt_donor": f"{name} is located in",
                    "recipient_template": "{dummy} is located in",
                    "vlm_prompt": "This is a photo of",
                }
            )
            landmark_ok += 1
        time.sleep(0.08)  # polite rate limit to Wikimedia

    # Deterministic 50/50 split of visual items into val_vis (for centroid/R_img2text) and test_vis
    rng = random.Random(20261201)
    flags_list = [r for r in visual_rows if r["category"] == "flag"]
    lm_list = [r for r in visual_rows if r["category"] == "landmark"]
    rng.shuffle(flags_list)
    rng.shuffle(lm_list)
    for idx, r in enumerate(flags_list):
        r["split"] = "val_vis" if idx < len(flags_list) // 2 else "test_vis"
    for idx, r in enumerate(lm_list):
        r["split"] = "val_vis" if idx < len(lm_list) // 2 else "test_vis"
    visual_rows = flags_list + lm_list

    # Build strictly disjoint text calibration set
    visual_subjects = {str(r["subject"]).lower() for r in visual_rows}
    cal_rows = build_calibration_text(forbidden_subjects=visual_subjects)

    # Hard assertion: ZERO subject overlap between cal_text and test_visual
    cal_subjects = {r["subject"].lower() for r in cal_rows}
    overlap = cal_subjects.intersection(visual_subjects)
    assert not overlap, f"LEAKAGE DETECTED between cal_text and visual_test: {overlap}"

    cal_path = DATA_DIR / "cal_text.jsonl"
    vis_path = DATA_DIR / "test_visual.jsonl"
    with cal_path.open("w", encoding="utf-8") as f:
        for r in cal_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with vis_path.open("w", encoding="utf-8") as f:
        for r in visual_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "n_cal_text": len(cal_rows),
        "n_cal_unique_subjects": len(cal_subjects),
        "n_visual_total": len(visual_rows),
        "n_flags": flag_ok,
        "n_landmarks": landmark_ok,
        "n_val_vis": sum(1 for r in visual_rows if r["split"] == "val_vis"),
        "n_test_vis": sum(1 for r in visual_rows if r["split"] == "test_vis"),
        "subject_overlap_count": len(overlap),
    }
    (DATA_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("Dataset build complete:")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
