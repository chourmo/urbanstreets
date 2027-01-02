"""Documentation of the columns of the networks, written in the Parquet files.

Each column gets a description (in French, as the column names), and a unit or
the name of its BD TOPO column when there is one (see provenancehelpers). The
columns absent from a file are ignored.
"""

_LINEAIRE = (
    " ; sur un arc fusionné, la valeur de la plus grande longueur, le détail le "
    "long de l'arc dans lineaire"
)
_BOOLEEN = (
    " (BD TOPO) ; sur un arc fusionné, vrai si vrai sur une partie de l'arc, le "
    "détail dans lineaire"
)
_CALCULE = (
    ", calculé par le parseur (schéma par défaut) ; sur un arc fusionné, vrai si "
    "vrai sur une partie de l'arc, le détail dans lineaire"
)
_EMPRISE = (
    "Largeur de l'emprise de la rue à {cote} de la géométrie, depuis l'axe, par "
    "segments ; celle du milieu pour un segment en biais, dont lineaire donne les "
    "largeurs aux deux bouts ; NA dans un carrefour et sans emprise "
    "(Streets.add_right_of_way)"
)
_ETAT = (
    "Origine de l'emprise à {cote} de la géométrie : estimée (façades et images), "
    "cadastre (îlots), corrigée (limite dessinée) ou validée (estimation "
    "vérifiée), NA sans emprise (Streets.add_right_of_way, Streets.apply_corrections)"
)
_TROTTOIR = (
    "Largeur du trottoir à {cote} de la géométrie, estimée : ce que la chaussée et les "
    "aménagements laissent de l'emprise, arbres et stationnement compris ; 0 sans "
    "trottoir, NA si inconnue (emprise à son minimum), dans un carrefour, une place ou "
    "une rue fermée aux voitures (Streets.add_sidewalks)"
)
_PROFIL = (
    " ; celui de la plus grande longueur, les autres le long de la rue dans lineaire ; "
    "un demi-profil pour une voie d'une double chaussée ; NA sans emprise, dans un "
    "carrefour ou une place (Streets.add_profiles)"
)
_ACCES = "Accès {mode} : vrai si ouvert, faux si fermé, NA si restreint"
_DIRECTION = (
    "Sens de circulation {mode} : vrai pour un seul sens dans le sens de la "
    "géométrie, faux pour un seul sens à contresens, NA pour les deux sens"
)
_AMENAGEMENT = (
    "Aménagement cyclable du côté {cote} de la géométrie, NA sans aménagement, "
    "sinon {{type, sens, decalage}} : type Piste, Bande, Mixte (partagé avec les "
    "piétons), Voie verte ou Rampe ; sens vrai dans le sens de la géométrie, faux "
    "à contresens, NA dans les deux sens ; celui de la plus grande longueur d'un "
    "arc fusionné ; une piste qui longe la voie devient son aménagement, dans "
    "les deux sens, avec decalage, la distance médiane de la piste à la voie (m), "
    "NA pour les aménagements de la BD TOPO"
)
_ILOT = (
    "Îlot sans obstacle du côté {cote} de la géométrie (Streets.add_islands), NA "
    "sans îlot, sinon {{id, type, ecart}} : id commun aux rues autour de l'îlot ; "
    "type Place (sur toutes les rues autour) ou Contre-allée (sur les deux côtés "
    "parallèles) ; ecart, la distance médiane entre ces deux côtés (m), NA pour "
    "une place"
)
_VOIE_BUS = (
    "Voie réservée aux bus du côté {cote} de la géométrie, NA sans voie, sinon "
    "{{type, sens, decalage}} : une voie réservée aux bus (fermée aux voitures) "
    "qui longe la voie devient sa voie bus, type Bus ; sens vrai dans le sens de "
    "la géométrie, faux à contresens, NA dans les deux sens (les bus circulent "
    "aussi sur la voie dans ce sens) ; decalage, la distance médiane de la voie "
    "bus à la voie (m) ; les voies bus dessinées sur la voie dans la BD TOPO "
    "(reserve_aux_bus) restent dans direction_tc"
)
_ADRESSE = (
    "Adresses du côté {cote}, NA sans adresse, sinon {{identifiant_voie_ban, "
    "numeros}} : l'identifiant BAN de la voie, et les numéros de chaque tronçon "
    "numéroté {{debut, fin, entre: [debut, fin]}} (numéros en texte, positions le "
    "long de l'arc de 0 à 1)"
)

_TRAMWAY = (
    "Tramway du côté {cote} de la géométrie, NA sans tramway, sinon {{voies, "
    "decalage}} : un tramway parallèle à la voie, à 20 m au plus et au même niveau, "
    "sur la rue la plus proche, à défaut la rue piétonne, "
    "avec son nombre de voies et la distance de son axe à celui de la voie (m), "
    "proche de 0 au milieu de la voie ; la plus grande longueur d'un arc, le détail "
    "dans lineaire. Le tramway est aussi un arc Ferroviaire"
)
_GARE = (
    "Gare ou station {bout} point d'un arc ferroviaire, son nom ou sa nature, NA "
    "sans gare ; les voies sont coupées aux gares"
)

_NETWORK = {
    "source": {"description": "Identifiant du nœud de départ de l'arc"},
    "target": {"description": "Identifiant du nœud d'arrivée de l'arc"},
    "importance": {
        "description": "Importance de l'arc dans le réseau (BD TOPO) ; la plus "
        "petite d'un arc fusionné"
    },
    "cleabs": {
        "description": "Identifiant unique de l'arc : le cleabs d'un de ses tronçons "
        "BD TOPO, le plus petit qui n'est pas coupé entre plusieurs arcs ; un nombre "
        "négatif pour un morceau de tronçon dont le cleabs nomme un autre arc, avec "
        "ses tronçons dans troncons"
    },
    "commune_gauche": {
        "description": "Code INSEE de la commune à gauche de l'arc",
        "source_column": "insee_commune_gauche",
    },
    "commune_droite": {
        "description": "Code INSEE de la commune à droite de l'arc",
        "source_column": "insee_commune_droite",
    },
    "nature": {
        "description": "Nature de l'arc (BD TOPO) : Route, Sentier, Maritime ou "
        "Ferroviaire"
    },
    "nature_detaillee": {
        "description": "Nature détaillée de l'arc (BD TOPO), dont Rond-point pour "
        "les arcs d'un anneau, Bretelle, Escalier, Piste, Voie verte ou Mixte ; "
        "NA sans précision"
    },
    "acces_vl": {"description": _ACCES.format(mode="des voitures")},
    "acces_tc": {
        "description": _ACCES.format(mode="des transports en commun")
        + " ; les voies réservées aux bus sont ouvertes"
    },
    "acces_velo": {
        "description": _ACCES.format(mode="des vélos")
        + " ; celui des piétons, fermé dans les escaliers, ouvert sur les voies "
        "avec un aménagement cyclable"
    },
    "acces_pieton": {
        "description": _ACCES.format(mode="des piétons")
        + " ; fermé sur les autoroutes, bretelles, bacs, pistes cyclables et voies "
        "de plus de 90 km/h"
    },
    "direction_vl": {"description": _DIRECTION.format(mode="des voitures")},
    "direction_tc": {"description": _DIRECTION.format(mode="des transports en commun")},
    "direction_velo": {
        "description": _DIRECTION.format(mode="des vélos")
        + " ; double sens sur les sens uniques avec un double sens cyclable"
    },
    "direction_pieton": {"description": _DIRECTION.format(mode="des piétons")},
    "nom_voie": {"description": "Nom de la voie"},
    "longueur": {"description": "Longueur 2D de l'arc", "unit": "m"},
    "vitesse_moyenne_vl": {
        "description": "Vitesse moyenne des voitures, au moins 10 km/h sur les "
        "voies ouvertes aux voitures ou aux bus ; sur un arc fusionné, la moyenne "
        "pondérée par le temps de parcours",
        "unit": "km/h",
    },
    "position_par_rapport_au_sol": {
        "description": "Position par rapport au sol (BD TOPO)" + _LINEAIRE
    },
    "nombre_de_voies": {"description": "Nombre de voies (BD TOPO)" + _LINEAIRE},
    "largeur_de_chaussee": {
        "description": "Largeur de la chaussée (BD TOPO)" + _LINEAIRE,
        "unit": "m",
    },
    "periode_de_fermeture": {
        "description": "Période de fermeture (BD TOPO)" + _LINEAIRE
    },
    "itineraire_vert": {"description": "Itinéraire vert" + _BOOLEEN},
    "urbain": {"description": "Arc en zone urbaine" + _BOOLEEN},
    "matieres_dangereuses_interdites": {
        "description": "Matières dangereuses interdites" + _BOOLEEN
    },
    "delestage": {"description": "Itinéraire de délestage" + _BOOLEEN},
    "type_autoroutier": {
        "description": "Nature « Type autoroutier »" + _CALCULE,
        "source_column": "nature",
    },
    "chaussee_separee": {
        "description": "Nature « Type autoroutier » ou « Route à 2 chaussées »"
        + _CALCULE,
        "source_column": "nature",
    },
    "voie_centrale_banalisee": {
        "description": "Restriction « Chaussée à voie centrale banalisée »" + _CALCULE,
        "source_column": "nature_de_la_restriction",
    },
    "peage": {
        "description": "Accès des voitures ou des piétons « A péage »" + _CALCULE
    },
    "gue": {
        "description": "Position par rapport au sol « Gué ou radier »" + _CALCULE,
        "source_column": "position_par_rapport_au_sol",
    },
    "controle": {
        "description": "Restriction « Plot amovible », « Passage barré » ou "
        "« Entrée avec gardien »" + _CALCULE,
        "source_column": "nature_de_la_restriction",
    },
    "restriction": {
        "description": "Restrictions de gabarit et de poids, NA sans restriction, "
        "sinon {hauteur, poids_total, poids_par_essieu, largeur, longueur} : la "
        "plus petite le long de l'arc, NA si absente (unités de la BD TOPO)"
    },
    "amenagement_cyclable_gauche": {"description": _AMENAGEMENT.format(cote="gauche")},
    "amenagement_cyclable_droit": {"description": _AMENAGEMENT.format(cote="droit")},
    "voie_bus_gauche": {"description": _VOIE_BUS.format(cote="gauche")},
    "voie_bus_droit": {"description": _VOIE_BUS.format(cote="droit")},
    "tramway_gauche": {"description": _TRAMWAY.format(cote="gauche")},
    "tramway_droit": {"description": _TRAMWAY.format(cote="droit")},
    "double_chaussee": {
        "description": "Double chaussée, NA pour une voie ordinaire, sinon {id, debut, "
        "fin, cote, decalage} : les deux chaussées d'une voie à terre-plein central "
        "sont ramenées sur leur ligne médiane, en deux arcs à sens unique de sens "
        "opposés ; id du tronçon de double chaussée (le même pour les deux sens), "
        "debut et fin de l'arc le long de la ligne médiane (m), cote de la chaussée "
        "(droite pour celle qui suit le sens de la ligne médiane, gauche pour "
        "l'autre), decalage de la chaussée par rapport à la ligne médiane (m, "
        "distance médiane)"
    },
    "lineaire": {
        "description": "Détail des valeurs qui changent le long de l'arc, NA si "
        "aucune ne change : un champ par colonne concernée, NA si sa valeur ne "
        "change pas, sinon une liste de règles {valeur, entre: [debut, fin]} "
        "(positions le long de la géométrie, de 0 à 1, en fraction de la longueur "
        "2D) ; pour une emprise en biais, bouts : [valeur au début, valeur à la fin], "
        "valeur étant celle du milieu"
    },
    "troncons": {
        "description": "Tronçons BD TOPO de l'arc, dans l'ordre : {cleabs, entre: "
        "[debut, fin]}, positions le long de l'arc de 0 à 1. NA quand l'arc est "
        "fait de son seul cleabs en entier"
    },
    "adresse_gauche": {"description": _ADRESSE.format(cote="gauche")},
    "adresse_droite": {"description": _ADRESSE.format(cote="droit")},
    "gare_debut": {"description": _GARE.format(bout="au premier")},
    "gare_fin": {"description": _GARE.format(bout="au dernier")},
    "geometry": {"description": "Géométrie de l'arc"},
    "bbox": {
        "description": "Emprise de la géométrie (GeoParquet 1.1), pour lire une "
        "zone sans lire tout le fichier"
    },
}

# added by Streets.add_islands and Streets.add_right_of_way
STREETS_COLUMNS = {
    "emprise_gauche": {
        "description": _EMPRISE.format(cote="gauche") + _LINEAIRE,
        "unit": "dm",
    },
    "emprise_droite": {
        "description": _EMPRISE.format(cote="droite") + _LINEAIRE,
        "unit": "dm",
    },
    "etat_emprise_gauche": {"description": _ETAT.format(cote="gauche") + _LINEAIRE},
    "etat_emprise_droite": {"description": _ETAT.format(cote="droite") + _LINEAIRE},
    "trottoir_gauche": {
        "description": _TROTTOIR.format(cote="gauche") + _LINEAIRE,
        "unit": "dm",
    },
    "trottoir_droit": {
        "description": _TROTTOIR.format(cote="droite") + _LINEAIRE,
        "unit": "dm",
    },
    "profil": {
        "description": "Profil en travers estimé : types des éléments de gauche à "
        "droite de la géométrie, séparés par une espace ; s trottoir, m partagé entre "
        "piétons et vélos, b vélo, B bus, l tramway, d voie de circulation, t "
        "terre-plein, f rue fermée aux voitures, x reste ; sens > dans le sens de la "
        "géométrie, < à contresens, = les deux ou inconnu" + _PROFIL
    },
    "profil_largeurs": {
        "description": "Largeurs des éléments de profil, dans le même ordre" + _PROFIL,
        "unit": "dm",
    },
    "place_id": {
        "description": "Identifiant de la place qui contient la plus grande partie "
        "de l'arc : le cleabs de l'arc qui porte son polygone, NA hors d'une place "
        "(Streets.add_right_of_way)"
    },
    "emprise_place": {
        "description": "Polygone de la place, sur un seul de ses arcs, ou sur "
        "l'arc le plus proche pour une place sans arc, NA pour les autres "
        "(Streets.add_right_of_way)"
    },
    "ilot_gauche": {"description": _ILOT.format(cote="gauche")},
    "ilot_droit": {"description": _ILOT.format(cote="droit")},
    "contre_allee": {
        "description": "Contre-allée (Streets.add_islands), NA pour les autres "
        "voies, sinon {role, principale, cote, ecart} : role Contre-allée, ou "
        "Raccord pour une voie d'au plus 40 m qui la relie à la voie principale ; "
        "principale est le cleabs de la voie principale, NA si inconnu, cote le "
        "côté de celle-ci (gauche ou droite de sa géométrie) où se trouve la "
        "contre-allée, ecart l'écart médian entre "
        "les deux axes (m) ; une contre-allée sans nom peut aussi être une desserte "
        "de stationnement"
    },
}
"""Documentation of the columns that Streets adds to a network."""

COLUMNS = _NETWORK | STREETS_COLUMNS
"""Documentation of the columns of the networks of BDTopoFilter and Streets."""
