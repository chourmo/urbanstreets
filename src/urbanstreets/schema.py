from dataclasses import dataclass, field

# bike lane values of BDTopo and their short names
BIKE_LANES = {
    "Piste cyclable": "Piste",
    "Bande cyclable": "Bande",
    "Aménagement mixte hors voie verte": "Mixte",
    "Double sens cyclable non matérialisé": "Double sens",
    "Goulotte ou rampe": "Rampe",
}


@dataclass(frozen=True)
class BDTopoRouteSchema:
    """Names and values of the BD TOPO roads and of the network.

    The default schema reads BD TOPO 3.x. Its fields give the layers, the BD
    TOPO columns read, their renamings and value mappings, the names of the
    network columns and the direction values. Change a field by creating a
    schema with it, such as ``BDTopoRouteSchema(route_layer="troncon")``; the
    changed fields are written in the provenance of the network.
    """

    # layers
    route_layer: str = "troncon_de_route"
    commune_layer: str = "commune"
    commune_code: str = "code_insee"
    rail_layer: str = "troncon_de_voie_ferree"
    station_layer: str = "equipement_de_transport"

    # parser file names
    parser_file: str = "parsed.parquet"
    restricted_file: str = "restricted.parquet"
    no_acces_file: str = "no_acces.parquet"

    # bdtopo columns
    sens_circulation: str = "sens_de_circulation"
    reserve_bus: str = "reserve_aux_bus"

    # route attributes in dataframe
    source: str = "source"
    target: str = "target"
    longueur: str = "longueur"

    ## modal acces columns
    acces_vl: str = "acces_vl"
    acces_velo: str = "acces_velo"
    acces_transit: str = "acces_tc"
    acces_pieton: str = "acces_pieton"

    ## modal direction columns
    dir_vl: str = "direction_vl"
    dir_velo: str = "direction_velo"
    dir_transit: str = "direction_tc"
    dir_pieton: str = "direction_pieton"

    ## direction values
    forward: bool = True
    backward: bool = False
    bidi = None

    ## access values
    noacces: str = "Physiquement impossible"

    # other
    nom_rue: str = "nom_voie"
    vitesse_vl: str = "vitesse_moyenne_vl"
    urbain: str = "urbain"
    nature_detaillee: str = "nature_detaillee"
    position_sol: str = "position_par_rapport_au_sol"

    # dedicated bike paths: values of nature_detaillee (renamed) of the arcs that
    # cars cannot use; along a road, they become bike lanes of the road
    bike_paths: list[str] = field(
        default_factory=lambda: ["Piste", "Mixte", "Voie verte"]
    )

    amgt_velo: list[str] = field(
        default_factory=lambda: [
            "amenagement_cyclable_gauche",
            "amenagement_cyclable_droit",
        ]
    )
    # linear values: a column with the details of the values that change along an
    # arc, as lists of rules {valeur, entre: [debut, fin]}, positions from 0 to 1
    lineaire: str = "lineaire"
    rule_value: str = "valeur"
    rule_between: str = "entre"

    largeur_chaussee_mini: int = 2  # per lane

    # railways: nature of their arcs, and nature_detaillee of each BD TOPO nature;
    # the other natures are not read
    ferroviaire: str = "Ferroviaire"
    rail_natures: dict[str, str] = field(
        default_factory=lambda: {
            "Voie ferrée principale": "Train",
            "LGV": "LGV",
            "Voie de service": "Voie de service",
            "Tramway": "Tramway",
            "Métro": "Métro",
            "Funiculaire ou crémaillère": "Funiculaire",
        }
    )
    # railways without passengers
    rail_service: str = "Voie de service"
    # BD TOPO natures of the railways of each nature of station
    station_natures: dict[str, list[str]] = field(
        default_factory=lambda: {
            "Gare voyageurs uniquement": ["Voie ferrée principale", "LGV"],
            "Gare voyageurs et fret": ["Voie ferrée principale", "LGV"],
            "Arrêt voyageurs": ["Voie ferrée principale", "LGV"],
            "Station de tramway": ["Tramway"],
            "Station de métro": ["Métro"],
        }
    )
    # name of the station at the first and last points of an arc
    gare: tuple[str, str] = ("gare_debut", "gare_fin")
    # tram along a street, on its left and on its right
    tramway: tuple[str, str] = ("tramway_gauche", "tramway_droit")

    # ----------------------------------------------------------------------------------
    # route queries

    # base query of every layer, to only keep existing rows
    shared_query: str = 'etat_de_l_objet="En service"'

    # drop dfci rows
    route_dfci_query: str = " and (piste_dfci IS NULL OR NOT piste_dfci)"

    # used when the parser's rural parameter is False: keep the urban arcs, the arcs
    # that are not Sentier, Chemin or Escalier, and the arcs with an address name
    route_rural_query: str = (
        " AND ((urbain) OR ((nature != 'Sentier') AND (nature!='Chemin')  AND "
        "(nature != 'Escalier') ) OR (nom_voie_ban_gauche IS NOT NULL) OR "
        "(nom_voie_ban_droite IS NOT NULL))"
    )

    # ----------------------------------------------------------------------------------
    # other tables queries

    # zones where walk access is restricted: key is a Geopackage table, value is a query
    restricted_query: dict[str, str] = field(
        default_factory=lambda: {
            "cimetiere": "",
            "zone_d_activite_ou_d_interet": (
                ' and ((nature IN ("Hôpital", "Maison de retraite", "Stade", "Golf", '
                '"Hippodrome", "Université", "Parc des expositions", "Camping")) or '
                '(nature_detaillee ="Parc"))'
            ),
        }
    )

    # zones where walk is forbidden (no access): key is a Geopackage table, value is a
    # query
    acces_query: dict[str, str] = field(
        default_factory=lambda: {
            "zone_d_activite_ou_d_interet": (
                ' and (nature IN ("Carrière", "Déchèterie", "Enceinte militaire", '
                '"Sports mécaniques"))'
            ),
            "equipement_de_transport": (
                ' and (nature = "Port") and ((nature_detaillee != "Port de plaisance") '
                "or (nature_detaillee IS NULL))"
            ),
            "aerodrome": ' and (nature = "Aérodrome")',
        }
    )

    # ----------------------------------------------------------------------------------
    # import

    # columns to extract from bdtopo for routes
    columns: list[str] = field(
        default_factory=lambda: [
            "cleabs",
            "nature",
            "importance",
            "position_par_rapport_au_sol",
            "nombre_de_voies",
            "largeur_de_chaussee",
            "itineraire_vert",
            "urbain",
            "vitesse_moyenne_vl",
            "acces_vehicule_leger",
            "acces_pieton",
            "nature_de_la_restriction",
            "periode_de_fermeture",
            "restriction_de_hauteur",
            "restriction_de_poids_total",
            "restriction_de_poids_par_essieu",
            "restriction_de_largeur",
            "restriction_de_longueur",
            "matieres_dangereuses_interdites",
            "borne_debut_gauche",
            "borne_debut_droite",
            "borne_fin_gauche",
            "borne_fin_droite",
            "insee_commune_gauche",
            "insee_commune_droite",
            "liens_vers_route_nommee",
            "liens_vers_itineraire_autre",
            "delestage",
            "nom_collaboratif_gauche",
            "nom_collaboratif_droite",
            "nom_voie_ban_gauche",
            "nom_voie_ban_droite",
            "identifiant_voie_ban_gauche",
            "identifiant_voie_ban_droite",
            "sens_amenagement_cyclable_gauche",
            "sens_amenagement_cyclable_droit",
            "amenagement_cyclable_gauche",
            "amenagement_cyclable_droit",
            "vitesse_collaborative",
            "sens_de_circulation",
            "reserve_aux_bus",
            "geometry",
        ]
    )

    # optional metadata columns to extract from bdtopo for routes
    metadata_columns: list[str] = field(
        default_factory=lambda: [
            "sources",
            "date_creation",
            "date_modification",
            "date_d_apparition",
            "date_de_confirmation",
            "date_de_mise_en_service",
            "methode_d_acquisition_planimetrique",
            "precision_planimetrique",
            "methode_d_acquisition_altimetrique",
            "precision_altimetrique",
            "fictif",
            "source_voie_ban_gauche",
            "source_voie_ban_droite",
        ]
    )

    # type change for columns, if date, convert with to_datetime
    recast: dict[str, str] = field(
        default_factory=lambda: {
            "importance": "int8[pyarrow]",
            "nombre_de_voies": "int16[pyarrow]",
            "position_par_rapport_au_sol": "int8[pyarrow]",
            "date_creation": "date",
            "date_modification": "date",
            "date_d_apparition": "date",
            "date_de_confirmation": "date",
            "date_de_mise_en_service": "date",
        }
    )

    # ----------------------------------------------------------------------------------
    # remap values

    # copy column=value in a new column nature_detaillee
    to_nature_detaillee: dict[str, list[str]] = field(
        default_factory=lambda: {
            "nature": [
                "Bretelle",
                "Rond-point",
                "Route empierrée",
                "Escalier",
            ],
            "nature_de_la_restriction": [
                "Aménagement mixte hors voie verte",
                "Double sens cyclable non matérialisé",
                "Piste cyclable",
                "Voie verte",
            ],
        }
    )

    # column=value is of type cyclable
    nature_rest_velo: dict[str, list[str]] = field(
        default_factory=lambda: {
            "nature_de_la_restriction": [
                "Aménagement mixte hors voie verte",
                "Piste cyclable",
                "Voie verte",
            ],
        }
    )

    # contraflow bike lanes without marking: bikes go both ways
    bike_contraflow: dict[str, list[str]] = field(
        default_factory=lambda: {
            "nature_detaillee": ["Double sens cyclable non matérialisé"],
        }
    )

    # column: values for which acces_vehicule_leger is False
    no_access_vl: dict[str, list[str]] = field(
        default_factory=lambda: {
            "nature": [
                "Sentier",
                "Escalier",
                "Bac ou liaison maritime",
            ]
        }
    )

    # column: values for which acces_pieton is False
    no_access_pieton: dict[str, list[str]] = field(
        default_factory=lambda: {
            "nature": [
                "Bretelle",
                "Bac ou liaison maritime",
            ]
        }
    )

    # column: values for which acces_velo is False, except with a bike lane
    no_access_velo: dict[str, list[str]] = field(
        default_factory=lambda: {
            "nature": [
                "Escalier",
            ]
        }
    )

    # car speed (vitesse_moyenne_vl, km/h) above which walk and bikes are closed
    walk_max_speed: int = 90

    # keys are column of type string list, values are the prefix to remove before
    # converting to a list of ints
    str_list: dict[str, str] = field(
        default_factory=lambda: {
            "liens_vers_route_nommee": {
                "prefix": "ROUTNOMM",
                "dtype": "int64[pyarrow]",
                "sep": "/",
            },
            "liens_vers_itineraire_autre": {
                "prefix": "ITI_AUT_",
                "dtype": "int64[pyarrow]",
                "sep": "/",
            },
        }
    )

    # mapper for direction columns
    direction_map: dict[str, bool] = field(
        default_factory=lambda: {
            "Double sens": None,
            "Sens direct": True,
            "Sens inverse": False,
            "Sans objet": None,
        }
    )

    # mapper for access columns
    access_map: dict[str, bool | None] = field(
        default_factory=lambda: {
            "Libre": True,
            "Passage difficile": True,
            "A péage": True,
            "Restreint aux ayants droit": None,
            "Physiquement impossible": False,
        }
    )

    # Map value to Na : most common values should be Na so that they are not grouped in
    # dict or arent meaningful for analysis
    map_na: dict[str, list[str] | float | bool] = field(
        default_factory=lambda: {
            "position_par_rapport_au_sol": ["0", "Gué ou radier"],
            "largeur_de_chaussee": 0,
            "type_autoroutier": False,
            "itineraire_vert": False,
            "chaussee_separee": False,
            "urbain": False,
            "voie_centrale_banalisee": False,
            "peage": False,
            "gue": False,
            "controle": False,
        }
    )

    # create a boolean column based on one or many columns and values, replace by na
    bool_columns: dict[str, dict[str, list[str] | str]] = field(
        default_factory=lambda: {
            "type_autoroutier": {
                "nature": "Type autoroutier",
            },
            "chaussee_separee": {
                "nature": ["Type autoroutier", "Route à 2 chaussées"],
            },
            "voie_centrale_banalisee": {
                "nature_de_la_restriction": "Chaussée à voie centrale banalisée",
            },
            "peage": {
                "acces_vehicule_leger": "A péage",
                "acces_pieton": "A péage",
            },
            "gue": {
                "position_par_rapport_au_sol": "Gué ou radier",
            },
            "controle": {
                "nature_de_la_restriction": [
                    "Plot amovible",
                    "Passage barré",
                    "Entrée avec gardien",
                ],
            },
        }
    )

    # ----------------------------------------------------------------------------------
    # finalization of data

    # columns to drop
    drop_columns: list[str] = field(
        default_factory=lambda: [
            "nature_de_la_restriction",
            "vitesse_collaborative",
            "sens_de_circulation",
            "reserve_aux_bus",
        ]
    )

    # BDTopo columns renamed by the parser, at the end of its cleaning
    parser_rename: dict[str, str] = field(
        default_factory=lambda: {
            "acces_vehicule_leger": "acces_vl",
            "insee_commune_gauche": "commune_gauche",
            "insee_commune_droite": "commune_droite",
        }
    )

    # columns renamed by the filter, before merging
    rename: dict[str, str] = field(default_factory=dict)

    # columns:values to rename
    rename_values: dict[str, dict[str, str]] = field(
        default_factory=lambda: {
            "nature": {
                "Escalier": "Sentier",
                "Chemin": "Route",
                "Bretelle": "Route",
                "Route empierrée": "Route",
                "Route à 2 chaussées": "Route",
                "Type autoroutier": "Route",
                "Route à 1 chaussée": "Route",
                "Rond-point": "Route",
                "Bac ou liaison maritime": "Maritime",
            },
            "nature_detaillee": dict(BIKE_LANES),
            "amenagement_cyclable_gauche": dict(BIKE_LANES),
            "amenagement_cyclable_droit": dict(BIKE_LANES),
        }
    )

    # ----------------------------------------------------------------------------------
    # merge linear arcs

    # Revers Gauche Droite column names when merging
    reverse_gauche_droite: dict[str, str] = field(
        default_factory=lambda: {
            "amenagement_cyclable_droit": "amenagement_cyclable_gauche",
            "amenagement_cyclable_gauche": "amenagement_cyclable_droit",
            "sens_amenagement_cyclable_droit": "sens_amenagement_cyclable_gauche",
            "sens_amenagement_cyclable_gauche": "sens_amenagement_cyclable_droit",
            "decalage_amenagement_cyclable_droit": (
                "decalage_amenagement_cyclable_gauche"
            ),
            "decalage_amenagement_cyclable_gauche": (
                "decalage_amenagement_cyclable_droit"
            ),
            "voie_bus_droit": "voie_bus_gauche",
            "voie_bus_gauche": "voie_bus_droit",
            "sens_voie_bus_droit": "sens_voie_bus_gauche",
            "sens_voie_bus_gauche": "sens_voie_bus_droit",
            "decalage_voie_bus_droit": "decalage_voie_bus_gauche",
            "decalage_voie_bus_gauche": "decalage_voie_bus_droit",
            "commune_droite": "commune_gauche",
            "commune_gauche": "commune_droite",
            # reversing swaps both the sides and the ends of the arc
            "borne_fin_droite": "borne_debut_gauche",
            "borne_debut_droite": "borne_fin_gauche",
            "borne_fin_gauche": "borne_debut_droite",
            "borne_debut_gauche": "borne_fin_droite",
            "identifiant_voie_ban_gauche": "identifiant_voie_ban_droite",
            "identifiant_voie_ban_droite": "identifiant_voie_ban_gauche",
            "gare_debut": "gare_fin",
            "gare_fin": "gare_debut",
        }
    )

    # linear columns: their value may change along a merged arc. Each one gets the
    # value of the longest length of the arc (True if present for booleans), and the
    # details in the lineaire column where it changes
    merge_linear: list[str] = field(
        default_factory=lambda: [
            "position_par_rapport_au_sol",
            "nombre_de_voies",
            "largeur_de_chaussee",
            "itineraire_vert",
            "urbain",
            "periode_de_fermeture",
            "matieres_dangereuses_interdites",
            "delestage",
            "type_autoroutier",
            "chaussee_separee",
            "voie_centrale_banalisee",
            "peage",
            "gue",
            "controle",
        ]
    )

    # bike lanes of each side: one struct column per side {type, sens}, sens True
    # along the geometry, False against it, Na both ways, as BDTopo gives it
    # (relative to the digitizing direction). Linear values: the type and sens of
    # the longest length of the arc, and the details in the lineaire column.
    # Struct column: {field: column}
    amenagement_cyclable: dict[str, dict[str, str]] = field(
        default_factory=lambda: {
            "amenagement_cyclable_gauche": {
                "type": "amenagement_cyclable_gauche",
                "sens": "sens_amenagement_cyclable_gauche",
                "decalage": "decalage_amenagement_cyclable_gauche",
            },
            "amenagement_cyclable_droit": {
                "type": "amenagement_cyclable_droit",
                "sens": "sens_amenagement_cyclable_droit",
                "decalage": "decalage_amenagement_cyclable_droit",
            },
        }
    )

    # bus lanes of each side, from the roads reserved to buses that run along the
    # road: one struct column per side {type, sens, decalage}, as the bike lanes
    voie_bus: dict[str, dict[str, str]] = field(
        default_factory=lambda: {
            "voie_bus_gauche": {
                "type": "voie_bus_gauche",
                "sens": "sens_voie_bus_gauche",
                "decalage": "decalage_voie_bus_gauche",
            },
            "voie_bus_droit": {
                "type": "voie_bus_droit",
                "sens": "sens_voie_bus_droit",
                "decalage": "decalage_voie_bus_droit",
            },
        }
    )

    def side_lanes(self) -> dict[str, dict[str, str]]:
        """Struct columns of the lanes of each side (bike lanes, bus lanes):
        {struct column: {field: column}}"""
        return self.amenagement_cyclable | self.voie_bus

    # restrictions de gabarit, a routing constraint: one struct column, Na without
    # restriction, with the smallest value of each restriction along the arc, and
    # the details in the lineaire column where they change. BDTopo column: field
    restriction: str = "restriction"
    restriction_fields: dict[str, str] = field(
        default_factory=lambda: {
            "restriction_de_hauteur": "hauteur",
            "restriction_de_poids_total": "poids_total",
            "restriction_de_poids_par_essieu": "poids_par_essieu",
            "restriction_de_largeur": "largeur",
            "restriction_de_longueur": "longueur",
        }
    )

    # addresses of each side: one struct column per side, with the BAN street id
    # (constant on a merged arc) and the numbers of each numbered BDTopo arc, with
    # their positions along the merged arc
    adresse: dict[str, dict[str, str]] = field(
        default_factory=lambda: {
            "adresse_gauche": {
                "identifiant_voie_ban": "identifiant_voie_ban_gauche",
                "debut": "borne_debut_gauche",
                "fin": "borne_fin_gauche",
            },
            "adresse_droite": {
                "identifiant_voie_ban": "identifiant_voie_ban_droite",
                "debut": "borne_debut_droite",
                "fin": "borne_fin_droite",
            },
        }
    )
    adresse_numbers: str = "numeros"

    # BDTopo arcs of each arc: a list of {cleabs, entre: [debut, fin]}, in order
    # along the arc; the cleabs of the arc is one of them, or a negative number, see
    # unique_cleabs
    troncons: str = "troncons"

    # ----------------------------------------------------------------------------------
    # merging attribute function

    def merge_unique_cols(self) -> list[str]:
        """Dissociate mergeid by unique columns"""

        res = [
            "nature",
            self.acces_vl,
            self.acces_velo,
            self.acces_pieton,
            self.acces_transit,
            self.dir_vl,
            self.dir_pieton,
            self.dir_velo,
            self.dir_transit,
        ]
        return res

    def merge_unique_cols_no_na(self) -> list[str]:
        """Dissociate mergeid by unique columns, dont take into account na values.

        Arcs are not merged across a change of commune or of BAN street, so that
        both stay exact on every arc, with consistent address bounds"""
        return [
            self.nom_rue,
            self.nature_detaillee,
            "commune_gauche",
            "commune_droite",
            "identifiant_voie_ban_gauche",
            "identifiant_voie_ban_droite",
        ]

    def reverse_booleans(self) -> list[str]:
        """Boolean direction columns, negated when an arc is reversed"""
        res = [self.dir_vl, self.dir_velo, self.dir_transit]
        res.extend(x["sens"] for x in self.side_lanes().values())
        return res

    def merge_aggregation(self) -> list[tuple[str, str]]:
        """Return a list of tuples for aggregation in groupby"""
        agg = [
            (
                self.source,
                "first",
            ),
            (self.target, "last"),
            ("importance", "min"),
            ("cleabs", "min"),
            ("commune_gauche", "first"),
            ("commune_droite", "first"),
            ("identifiant_voie_ban_gauche", "first"),
            ("identifiant_voie_ban_droite", "first"),
            # a merged arc never goes through a station
            (self.gare[0], "first"),
            (self.gare[1], "last"),
        ]

        cols = self.merge_unique_cols() + self.merge_unique_cols_no_na()
        done = {x for x, _ in agg}
        agg.extend([(x, "first") for x in cols if x not in done])

        return agg

    # ----------------------------------------------------------------------------------
    # attribute functions

    def attrs(self) -> dict[str, str]:
        """Return a dictionary of final attributes in dataframe"""
        attrs = {
            "source": self.source,
            "target": self.target,
            "acces_vl": self.acces_vl,
            "acces_transit": self.acces_transit,
            "acces_velo": self.acces_velo,
            "acces_pieton": self.acces_pieton,
            "dir_vl": self.dir_vl,
            "dir_velo": self.dir_velo,
            "dir_transit": self.dir_transit,
            "dir_pieton": self.dir_pieton,
            "vitesse_vl": self.vitesse_vl,
            "urbain": self.urbain,
            "length": self.longueur,
            "lineaire": self.lineaire,
            "forward": self.forward,
            "backward": self.backward,
            "bidi": self.bidi,
            "amenagement_cyclable": "amenagement_cyclable",
        }
        return attrs
