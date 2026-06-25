"""
Seed script: Creates and populates sample.db with a film festival awards dataset.
Run: python3 data/seed.py
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "sample.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS directors (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    nationality TEXT,
    birth_year  INTEGER
);

CREATE TABLE IF NOT EXISTS films (
    id            INTEGER PRIMARY KEY,
    title         TEXT NOT NULL,
    director_id   INTEGER REFERENCES directors(id),
    year          INTEGER,
    country       TEXT,
    language      TEXT,
    genre         TEXT,
    runtime_min   INTEGER,
    synopsis      TEXT
);

CREATE TABLE IF NOT EXISTS festivals (
    id       INTEGER PRIMARY KEY,
    name     TEXT NOT NULL,
    country  TEXT,
    city     TEXT,
    founded  INTEGER,
    prestige TEXT   -- "Tier 1", "Tier 2", etc.
);

CREATE TABLE IF NOT EXISTS awards (
    id          INTEGER PRIMARY KEY,
    festival_id INTEGER REFERENCES festivals(id),
    film_id     INTEGER REFERENCES films(id),
    year        INTEGER,
    category    TEXT,
    result      TEXT   -- "Winner", "Nominee"
);

CREATE TABLE IF NOT EXISTS actors (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    nationality TEXT,
    birth_year  INTEGER
);

CREATE TABLE IF NOT EXISTS film_cast (
    film_id  INTEGER REFERENCES films(id),
    actor_id INTEGER REFERENCES actors(id),
    role     TEXT,
    PRIMARY KEY (film_id, actor_id)
);
"""

DIRECTORS = [
    (1,  "Akira Kurosawa",       "Japanese",   1910),
    (2,  "Ingmar Bergman",       "Swedish",    1918),
    (3,  "Federico Fellini",     "Italian",    1920),
    (4,  "Agnès Varda",          "French",     1928),
    (5,  "Werner Herzog",        "German",     1942),
    (6,  "Wong Kar-wai",         "Hong Kong",  1958),
    (7,  "Jane Campion",         "New Zealand",1954),
    (8,  "Pedro Almodóvar",      "Spanish",    1949),
    (9,  "Bong Joon-ho",         "South Korean",1969),
    (10, "Chloé Zhao",           "Chinese",    1982),
    (11, "Andrei Tarkovsky",     "Russian",    1932),
    (12, "Abbas Kiarostami",     "Iranian",    1940),
    (13, "Lars von Trier",       "Danish",     1956),
    (14, "Michael Haneke",       "Austrian",   1942),
    (15, "Céline Sciamma",       "French",     1978),
    (16, "Hirokazu Kore-eda",    "Japanese",   1962),
    (17, "Lucrecia Martel",      "Argentine",  1966),
    (18, "Apichatpong Weerasethakul", "Thai",  1970),
    (19, "Yorgos Lanthimos",     "Greek",      1973),
    (20, "Kelly Reichardt",      "American",   1964),
]

FILMS = [
    (1,  "Seven Samurai",              1,  1954, "Japan",       "Japanese",  "Drama/Action",   207, "A poor village hires seven samurai to combat bandits."),
    (2,  "Wild Strawberries",          2,  1957, "Sweden",      "Swedish",   "Drama",           91, "An aging professor reflects on his life during a road trip."),
    (3,  "8½",                         3,  1963, "Italy",       "Italian",   "Drama",          138, "A filmmaker struggles with creative block and his personal life."),
    (4,  "Cléo from 5 to 7",           4,  1962, "France",      "French",    "Drama",           90, "A pop singer wanders Paris awaiting medical test results."),
    (5,  "Fitzcarraldo",               5,  1982, "Germany",     "German",    "Adventure",      158, "An eccentric man attempts to haul a steamship over a mountain."),
    (6,  "In the Mood for Love",       6,  2000, "Hong Kong",   "Cantonese", "Romance",         98, "Two neighbors suspect their spouses are having an affair."),
    (7,  "The Piano",                  7,  1993, "New Zealand", "English",   "Drama",          121, "A mute pianist travels to New Zealand and falls in love."),
    (8,  "All About My Mother",        8,  1999, "Spain",       "Spanish",   "Drama",          101, "A nurse travels to Barcelona after her son dies in an accident."),
    (9,  "Parasite",                   9,  2019, "South Korea", "Korean",    "Thriller",       132, "A poor family schemes to become employed by a wealthy household."),
    (10, "Nomadland",                 10,  2020, "USA",         "English",   "Drama",          108, "A woman embarks on a journey living as a modern nomad."),
    (11, "Stalker",                   11,  1979, "USSR",        "Russian",   "Sci-Fi/Drama",   162, "A guide leads two men through a forbidden zone containing a room that grants wishes."),
    (12, "Taste of Cherry",           12,  1997, "Iran",        "Persian",   "Drama",           95, "A man drives through Tehran seeking someone to bury him after his suicide."),
    (13, "Melancholia",               13,  2011, "Denmark",     "English",   "Drama/Sci-Fi",   136, "Two sisters face the end of the world as a rogue planet approaches Earth."),
    (14, "Amour",                     14,  2012, "France",      "French",    "Drama",          127, "An elderly couple faces the aftermath of a stroke in their Paris apartment."),
    (15, "Portrait of a Lady on Fire",15,  2019, "France",      "French",    "Romance/Drama",  122, "A painter is commissioned to secretly portrait a young woman in 18th-century France."),
    (16, "Shoplifters",               16,  2018, "Japan",       "Japanese",  "Drama",          121, "A family of small-time crooks take in a young girl found outside in the cold."),
    (17, "La Ciénaga",                17,  2001, "Argentina",   "Spanish",   "Drama",           87, "Two dysfunctional families spend a hazy summer in the Argentine province of Salta."),
    (18, "Uncle Boonmee Who Can Recall His Past Lives", 18, 2010, "Thailand", "Thai", "Fantasy/Drama", 114, "A dying man is visited by his dead wife and long-lost son."),
    (19, "The Favourite",             19,  2018, "UK/Ireland",  "English",   "Period Drama",   119, "In 18th-century England, a new servant disrupts the relationship between a queen and her confidante."),
    (20, "First Cow",                 20,  2019, "USA",         "English",   "Western/Drama",  121, "Two unlikely companions attempt a small business venture in the Oregon Territory in the 1820s."),
    (21, "Rashomon",                   1,  1950, "Japan",       "Japanese",  "Drama",           88, "A murder is described in four contradictory ways by four witnesses."),
    (22, "The Seventh Seal",           2,  1957, "Sweden",      "Swedish",   "Drama",           96, "A knight plays chess with Death while returning from the Crusades."),
    (23, "La Dolce Vita",              3,  1960, "Italy",       "Italian",   "Drama",          174, "A journalist navigates a week of decadent nights in Rome."),
    (24, "Happy Together",             6,  1997, "Hong Kong",   "Cantonese", "Romance",         96, "Two gay men in a troubled relationship travel to Buenos Aires."),
    (25, "The Power of the Dog",       7,  2021, "New Zealand", "English",   "Western/Drama",  126, "A charismatic rancher unleashes his cruelty on his brother's new wife and her son."),
    (26, "Talk to Her",                8,  2002, "Spain",       "Spanish",   "Drama",          112, "Two men care for women who are in comas and form an unexpected friendship."),
    (27, "Memories of Murder",         9,  2003, "South Korea", "Korean",    "Crime/Drama",    132, "Two detectives investigate South Korea's first serial murders in a rural province."),
    (28, "The Rider",                 10,  2017, "USA",         "English",   "Drama",          104, "A champion rodeo rider faces an uncertain future after a severe head injury."),
    (29, "Mirror",                    11,  1975, "USSR",        "Russian",   "Drama",          107, "A dying man looks back at his childhood, his failed marriage, and wartime Russia."),
    (30, "The Wind Will Carry Us",    12,  1999, "Iran",        "Persian",   "Drama",          118, "A film crew arrives in a remote Kurdish village awaiting the death of an elderly woman."),
]

FESTIVALS = [
    (1,  "Cannes Film Festival",         "France",      "Cannes",       1946, "Tier 1"),
    (2,  "Venice Film Festival",         "Italy",       "Venice",       1932, "Tier 1"),
    (3,  "Berlin International Film Festival", "Germany", "Berlin",     1951, "Tier 1"),
    (4,  "Toronto International Film Festival", "Canada", "Toronto",    1976, "Tier 1"),
    (5,  "Sundance Film Festival",       "USA",         "Park City",    1978, "Tier 2"),
    (6,  "BFI London Film Festival",     "UK",          "London",       1957, "Tier 2"),
    (7,  "San Sebastián International Film Festival", "Spain", "San Sebastián", 1953, "Tier 2"),
    (8,  "Tribeca Film Festival",        "USA",         "New York",     2002, "Tier 2"),
    (9,  "Rotterdam International Film Festival", "Netherlands", "Rotterdam", 1972, "Tier 2"),
    (10, "ACID / Cannes",               "France",      "Cannes",       1993, "Tier 3"),
]

AWARDS = [
    # Cannes
    (1,  1,  21, 1951, "Grand Prix",          "Winner"),
    (2,  1,  3,  1963, "Palme d'Or",          "Winner"),
    (3,  1,  7,  1993, "Palme d'Or",          "Winner"),
    (4,  1,  12, 1997, "Palme d'Or",          "Winner"),
    (5,  1,  18, 2010, "Palme d'Or",          "Winner"),
    (6,  1,  9,  2019, "Palme d'Or",          "Winner"),
    (7,  1,  15, 2019, "Best Screenplay",     "Winner"),
    (8,  1,  16, 2018, "Palme d'Or",          "Winner"),
    (9,  1,  14, 2012, "Palme d'Or",          "Winner"),
    (10, 1,  13, 2011, "Best Director",       "Winner"),
    (11, 1,  17, 2001, "FIPRESCI Prize",      "Winner"),
    (12, 1,  6,  2000, "Best Director",       "Winner"),
    (13, 1,  4,  1962, "Special Jury Prize",  "Winner"),
    (14, 1,  30, 1999, "FIPRESCI Prize",      "Winner"),
    # Venice
    (15, 2,  1,  1954, "Silver Lion",         "Winner"),
    (16, 2,  5,  1982, "Best Director",       "Winner"),
    (17, 2,  10, 2020, "Golden Lion",         "Winner"),
    (18, 2,  25, 2021, "Silver Lion",         "Winner"),
    (19, 2,  11, 1979, "FIPRESCI Prize",      "Winner"),
    (20, 2,  9,  2019, "Best Screenplay",     "Nominee"),
    # Berlin
    (21, 3,  8,  1999, "Golden Bear",         "Winner"),
    (22, 3,  14, 2009, "Golden Bear",         "Nominee"),
    (23, 3,  26, 2002, "Golden Bear",         "Nominee"),
    (24, 3,  15, 2019, "Best Director",       "Nominee"),
    # Toronto
    (25, 4,  9,  2019, "People's Choice Award","Winner"),
    (26, 4,  10, 2020, "People's Choice Award","Winner"),
    (27, 4,  25, 2021, "People's Choice Award","Winner"),
    # Sundance
    (28, 5,  28, 2017, "Special Jury Prize",  "Winner"),
    (29, 5,  20, 2019, "Special Jury Prize",  "Nominee"),
    # London
    (30, 6,  24, 1997, "Best Film",           "Nominee"),
    (31, 6,  19, 2018, "Best Film",           "Winner"),
    (32, 6,  16, 2018, "Best Film",           "Nominee"),
]

ACTORS = [
    (1,  "Toshiro Mifune",      "Japanese",    1920),
    (2,  "Victor Sjöström",     "Swedish",     1879),
    (3,  "Marcello Mastroianni","Italian",      1924),
    (4,  "Corinne Marchand",    "French",      1931),
    (5,  "Klaus Kinski",        "German",      1926),
    (6,  "Maggie Cheung",       "Hong Kong",   1964),
    (7,  "Holly Hunter",        "American",    1958),
    (8,  "Cecilia Roth",        "Argentine",   1956),
    (9,  "Song Kang-ho",        "South Korean",1967),
    (10, "Frances McDormand",   "American",    1957),
    (11, "Kirsten Dunst",       "American",    1982),
    (12, "Emmanuelle Riva",     "French",      1927),
    (13, "Noémie Merlant",      "French",      1988),
    (14, "Adèle Haenel",        "French",      1989),
    (15, "Sakura Ando",         "Japanese",    1986),
    (16, "Olivia Colman",       "British",     1974),
    (17, "Benedict Cumberbatch","British",     1976),
    (18, "Lily Gladstone",      "American",    1986),
    (19, "Tony Leung Chiu-wai", "Hong Kong",   1962),
    (20, "Lucie Doucet",        "French",      1985),
]

FILM_CAST = [
    (1,  1,  "Kikuchiyo"),
    (2,  2,  "Professor Isak Borg"),
    (3,  3,  "Guido Anselmi"),
    (4,  4,  "Cléo"),
    (5,  5,  "Brian Sweeney Fitzgerald"),
    (6,  6,  "Mrs. Chan / Maggie"),
    (6,  19, "Mr. Chow / Tony"),
    (7,  7,  "Ada McGrath"),
    (8,  8,  "Manuela"),
    (9,  9,  "Ki-taek"),
    (10, 10, "Fern"),
    (13, 11, "Justine"),
    (14, 12, "Anne"),
    (15, 13, "Marianne"),
    (15, 14, "Héloïse"),
    (16, 15, "Osamu"),
    (19, 16, "Queen Anne"),
    (19, 17, "Robert Harley"),
    (25, 17, "Phil Burbank"),
    (24, 19, "Fai"),
    (21, 1,  "Tajomaru"),
]


def seed():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print(f"Removed existing database at {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript(SCHEMA)

    cur.executemany("INSERT INTO directors VALUES (?,?,?,?)", DIRECTORS)
    cur.executemany("INSERT INTO films VALUES (?,?,?,?,?,?,?,?,?)", FILMS)
    cur.executemany("INSERT INTO festivals VALUES (?,?,?,?,?,?)", FESTIVALS)
    cur.executemany("INSERT INTO awards VALUES (?,?,?,?,?,?)", AWARDS)
    cur.executemany("INSERT INTO actors VALUES (?,?,?,?)", ACTORS)
    cur.executemany("INSERT INTO film_cast VALUES (?,?,?)", FILM_CAST)

    conn.commit()
    conn.close()
    print(f"Database seeded successfully at {DB_PATH}")
    print(f"  {len(DIRECTORS)} directors")
    print(f"  {len(FILMS)} films")
    print(f"  {len(FESTIVALS)} festivals")
    print(f"  {len(AWARDS)} awards")
    print(f"  {len(ACTORS)} actors")
    print(f"  {len(FILM_CAST)} cast entries")


if __name__ == "__main__":
    seed()
