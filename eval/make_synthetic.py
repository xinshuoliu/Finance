"""Generate a synthetic labelled set (eval/synthetic_labels.csv).

A stand-in until the real, hand-labelled eval/labels.csv exists. Merchants are
real Quebec/Canada chains and typical statement strings, written by hand per
category, then expanded with seeded bank-style noise (store numbers, city and
province suffixes, reference codes). Rows are normalized and deduplicated with
the app's own normalize(), so keys look like those the cascade really sees.

    python -m eval.make_synthetic
"""

import random
from pathlib import Path

import pandas as pd

from ai.normalize import normalize

OUT = Path(__file__).resolve().parent / "synthetic_labels.csv"
SEED = 7

MERCHANTS: dict[str, list[str]] = {
    "Épicerie": [
        "METRO", "IGA", "PROVIGO", "MAXI", "SUPER C", "COSTCO WHOLESALE", "LOBLAWS", "WALMART SUPERCENTER",
        "ADONIS", "MARCHE JEAN TALON", "FRUITERIE 440", "BOUCHERIE HALAL", "PAVILLON DE LA VIANDE",
        "MARCHE TRADITION", "TIGRE GEANT", "FRESHCO", "SOBEYS", "NO FRILLS", "T&T SUPERMARKET",
        "BOULANGERIE ST-VIATEUR", "POISSONNERIE NOUVEAU PALAIS", "EPICERIE LA MAISON DU MONDE",
        "MARCHE ATWATER", "SAQ ALCOOL MAGASIN", "DEPANNEUR COUCHE-TARD ALIMENT", "ARMAND ET FILS EPICERIE",
        "MARCHE NEWTON", "LES FINS GOURMETS", "METRO PLUS", "PROVIGO LE MARCHE",
    ],
    "Restaurant": [
        "MCDONALD'S", "TIM HORTONS", "STARBUCKS", "SUBWAY", "A&W", "BURGER KING", "PIZZA HUT",
        "POUTINERIE LA BANQUISE", "SCHWARTZ'S DELI", "ST-HUBERT", "LA BELLE PROVINCE", "SUSHI SHOP",
        "BENNY ET CIE", "CAFE OLIMPICO", "SECOND CUP", "DOMINOS PIZZA", "DOORDASH RESTAURANT",
        "UBER EATS", "BAR LE BOCAL", "PIZZERIA NO 900", "RESTAURANT CHEZ ENZO", "BOUILLON BILK",
        "CAFE MYRIADE", "CHEZ CORA", "MANTRA SUSHI", "PIZZA SALVATORE", "DAIRY QUEEN", "LE PETIT BISTRO",
        "BRASSERIE ROSEMONT", "BUBBLE TEA ZONE", "KFC", "WENDY'S",
    ],
    "Achats": [
        "AMAZON.CA", "AMZN MKTP CA", "BEST BUY", "CANADIAN TIRE", "IKEA", "DOLLARAMA", "WINNERS",
        "SIMONS", "LA BAIE", "UNIQLO", "H&M", "ZARA", "APPLE STORE", "RONA", "HOME DEPOT", "STAPLES",
        "SQDC", "LULULEMON", "ARITZIA", "ALDO SHOES", "JYSK", "RENAUD-BRAY", "INDIGO BOOKS", "ETSY",
        "ALIEXPRESS", "WALMART.CA", "LEON FURNITURE", "BRICK", "ZARA HOME", "ATMOSPHERE SPORT",
    ],
    "Transport": [
        "ESSO", "SHELL", "PETRO-CANADA", "ULTRAMAR", "IRVING OIL", "STM RECHARGE OPUS", "OPUS CARTE",
        "EXO TRAIN", "AUTORITE REGIONALE DE TRANSPORT", "UBER TRIP", "LYFT", "TAXI COOP", "BIXI",
        "STATIONNEMENT INDIGO", "PARCOMETRE VILLE DE MONTREAL", "SAAQ", "VIA RAIL", "PEARSON PARKING",
        "AUTOBUS ORLEANS", "TOYOTA SERVICE", "GARAGE MIDAS", "CANADIAN TIRE GAS", "COUCHE-TARD ESSENCE",
        "AMT TRAIN", "STATIONNEMENT P1 AEROPORT", "CAA QUEBEC", "PNEUS ET MECANIQUE", "ENERGIE CARDIO ESSENCE",
    ],
    "Logement": [
        "LOYER LOGEMENT", "LOYER APPARTEMENT", "HYPOTHEQUE DESJARDINS", "HYPOTHEQUE BMO", "ASSURANCE HABITATION INTACT",
        "BELAIR ASSURANCE HABITATION", "TAXES MUNICIPALES VILLE DE MONTREAL", "TAXES SCOLAIRES", "SYNDICAT COPROPRIETE",
        "QUINCAILLERIE RENOVATION", "BMR MATERIAUX", "PLOMBERIE EXPRESS", "ELECTRICIEN SERVICE", "BUANDERIE LAVOMATIC",
        "GESTION LOCATIVE", "FRAIS DE CONDO", "PEINTURE BENJAMIN MOORE", "ASSURANCE LOCATAIRE", "DEMENAGEMENT EXPRESS",
        "ENTRETIEN MENAGER", "RENO-DEPOT", "ASSURANCE HABITATION DESJARDINS", "PORTAGE LOYER", "SERRURIER 24H",
    ],
    "Services publics": [
        "HYDRO-QUEBEC", "BELL CANADA", "VIDEOTRON", "ROGERS", "TELUS", "FIDO MOBILE", "KOODO", "VIRGIN PLUS",
        "ENERGIR GAZ", "ENBRIDGE", "FIZZ MOBILE", "DISTRIBUTEL", "ACANAC INTERNET", "TEKSAVVY", "EBOX INTERNET",
        "PUBLIC MOBILE", "BELL MOBILITE", "COGECO", "VIDEOTRON FACTURE", "ROGERS COMMUNICATIONS", "TELUS MOBILITE",
        "HYDRO ONE", "VILLE DE MONTREAL EAU", "CHATR MOBILE", "SASKTEL",
    ],
    "Santé": [
        "JEAN COUTU", "PHARMAPRIX", "UNIPRIX", "FAMILIPRIX", "BRUNET PHARMACIE", "PHARMACIE PROXIM", "CLINIQUE MEDICALE",
        "CLINIQUE DENTAIRE", "OPTOMETRISTE", "CLINIQUE DE PHYSIOTHERAPIE", "LENTILLES CONTACT", "ORTHODONTISTE",
        "PSYCHOLOGUE", "CHIROPRATICIEN", "OSTEOPATHE", "LABORATOIRE MEDICAL", "HOPITAL SAINTE-JUSTINE", "CLSC",
        "PHARMACIE JEAN COUTU", "CLINIQUE MEDECINE FAMILLE", "AUDIOLOGISTE", "OPTICIEN", "MASSOTHERAPIE",
        "DENTISTE", "CENTRE DE SANTE", "ENTREPOT DE LA SANTE",
    ],
    "Loisirs": [
        "CINEMA QUARTIER LATIN", "CINEPLEX", "FORUM CINEMA", "CINEMA BEAUBIEN", "SEPAQ PARCS QUEBEC", "MONT TREMBLANT",
        "BIODOME DE MONTREAL", "MUSEE DES BEAUX-ARTS", "CENTRE BELL BILLETS", "TICKETMASTER", "GYM ENERGIE CARDIO",
        "GOODLIFE FITNESS", "AIR CANADA", "AIR TRANSAT", "BOOKING.COM HOTEL", "AIRBNB", "HOTEL LE GERMAIN",
        "MEC PLEIN AIR", "SPORTS EXPERTS", "PATINOIRE CLUB", "YOGA STUDIO", "ESCALADE ESCALADE", "LA RONDE",
        "BOWLING STRIKE", "CASINO DE MONTREAL", "PARC JEAN-DRAPEAU", "FESTIVAL JUST FOR LAUGHS", "BILLETTERIE SPECTACLE",
        "ECOLE DE DANSE", "SKI BROMONT",
    ],
    "Abonnements": [
        "NETFLIX.COM", "SPOTIFY", "DISNEY PLUS", "APPLE.COM/BILL", "GOOGLE ONE", "AMAZON PRIME", "CRAVE", "YOUTUBE PREMIUM",
        "ADOBE CREATIVE CLOUD", "MICROSOFT 365", "DROPBOX", "NOTION LABS", "OPENAI CHATGPT", "GITHUB", "ICLOUD STORAGE",
        "AUDIBLE", "PATREON", "LE DEVOIR ABONNEMENT", "LA PRESSE PLUS", "NEW YORK TIMES", "DUOLINGO", "HBO MAX",
        "PARAMOUNT PLUS", "NORDVPN", "1PASSWORD", "MEDIUM MEMBERSHIP", "XBOX GAME PASS", "PLAYSTATION PLUS",
    ],
    "Revenu": [
        "PAIE DEPOT EMPLOYEUR", "DEPOT DIRECT SALAIRE", "PAYROLL DEPOSIT", "REMBOURSEMENT IMPOT REVENU QUEBEC",
        "REMBOURSEMENT ARC FEDERAL", "ALLOCATION CANADIENNE ENFANTS", "ASSURANCE EMPLOI PRESTATION", "CREDIT TPS",
        "DEPOT BOURSE AFE", "REMBOURSEMENT FRAIS", "DIVIDENDE PLACEMENT", "INTERET COMPTE EPARGNE", "DEPOT REMBOURSEMENT",
        "PAIE UNIVERSITE", "SALAIRE DEPOT DIRECT", "REMBOURSEMENT ASSURANCE", "RETOUR ACHAT CREDIT", "PRIME EMPLOYEUR",
        "DEPOT CLIENT FACTURE", "SUBVENTION", "PAIE CEGEP",
    ],
    "Transfert": [
        "VIREMENT INTERAC ENVOYE", "VIREMENT INTERAC RECU", "PAIEMENT CARTE DE CREDIT VISA", "PAIEMENT MASTERCARD",
        "VIREMENT EPARGNE", "TRANSFERT COMPTE CHEQUES", "PAIEMENT CARTE AMEX", "VIREMENT CELI", "VIREMENT REER",
        "TRANSFERT ENTRE COMPTES", "PAIEMENT VISA DESJARDINS", "PAIEMENT CARTE BMO", "VIREMENT VERS EPARGNE",
        "INTERAC E-TRANSFER", "REMBOURSEMENT PRET ETUDIANT", "PAIEMENT FACTURE CARTE", "TRANSFERT CELIAPP",
        "VIREMENT AUTOMATIQUE", "PAIEMENT MARGE DE CREDIT", "RETRAIT GUICHET", "VIREMENT WISE",
    ],
    "Autre": [
        "FRAIS DE SERVICE MENSUEL", "FRAIS DE COMPTE", "FRAIS INTERAC", "DON CROIX-ROUGE", "DON UNICEF", "POSTES CANADA",
        "SERVICE CANADA", "NOTAIRE HONORAIRES", "COTISATION ORDRE PROFESSIONNEL", "AMENDE CONSTAT INFRACTION",
        "FRAIS DE CHANGE", "IMPRIMERIE EXPRESS", "MESSAGERIE PUROLATOR", "FLEURISTE", "PHOTOGRAPHE STUDIO",
        "CLEFS MINUTE", "COUTURIERE RETOUCHES", "PRESSING NETTOYEUR", "CADEAU ANNIVERSAIRE", "CARTE CADEAU",
        "FRAIS DECOUVERT", "CERTIFICAT NAISSANCE DIRECTEUR ETAT CIVIL", "ANIMALERIE", "VETERINAIRE", "GARDERIE",
    ],
}

CITIES = ["MONTREAL", "LAVAL", "QUEBEC", "LONGUEUIL", "GATINEAU", "SHERBROOKE", "BROSSARD", "MONT-TREMBLANT"]


def decorate(name: str, rng: random.Random) -> str:
    """Produce a bank-statement style variant of a merchant name."""
    parts = [name]
    style = rng.random()
    if style < 0.35:
        parts.append(f"#{rng.randint(100, 99999)}")
    elif style < 0.5:
        parts.append(str(rng.randint(100, 999)))
    elif style < 0.6:
        parts[0] = f"ACHAT {name}"
    if rng.random() < 0.8:
        parts.append(rng.choice(CITIES))
        parts.append("QC")
    return " ".join(parts)


def build(seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: dict[str, tuple[str, str]] = {}
    counts: dict[str, int] = {}
    for category, names in MERCHANTS.items():
        for name in names:
            for _ in range(rng.randint(1, 4)):
                description = decorate(name, rng)
                key = normalize(description)
                if key and key not in rows:
                    rows[key] = (category, description)
                counts[key] = counts.get(key, 0) + 1
    data = [
        {"merchant_key": k, "category": c, "occurrences": counts[k], "example_description": d}
        for k, (c, d) in rows.items()
    ]
    return pd.DataFrame(data).sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    df = build()
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"Wrote {OUT} — {len(df)} merchant keys")
    print(df["category"].value_counts().to_string())
