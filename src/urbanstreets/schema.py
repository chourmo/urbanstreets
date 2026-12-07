from dataclasses import dataclass, field


@dataclass(frozen=True)
class BDTopoRouteSchema:
    """Schema for BDTopo route data"""

    version: int = 1
    bdtopo_version: int = 2026

    # layers
    route_layer: str = "troncon_de_route"

    # parser file names
    parser_file: str = "parsed.parquet"
    restricted_file: str = "restricted.parquet"
    no_acces_file: str = "no_acces.parquet"

    # bdtopo columns
    sens_circulation: str = "sens_de_circulation"
    reserve_bus: str = "reserve_aux_bus"

    # route attributes in dataframe
    source: str = "from"
    target: str = "to"

    ## modal acces columns
    acces_vl: str = "acces_vehicule_leger"
    acces_velo: str = "acces_velo"
    acces_transit: str = "acces_transit"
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
    libre: str = "Libre"
    restricted: str = "Restreint aux ayants droit"
    noacces: str = "Physiquement impossible"
    peage: str = "A péage"

    # other
    nom_rue: str = "nom_voie"
    vitesse_vl: str = "vitesse_moyenne_vl"
    urbain: str = "urbain"
    nature_detaillee: str = "nature_detaillee"

    amgt_velo: list[str] = field(
        default_factory=lambda: [
            "amenagement_cyclable_gauche",
            "amenagement_cyclable_droit",
        ]
    )
    # linear position names
    pos_from = "debut"
    pos_to = "fin"

    # struct columns
    struct_value = "valeur"
    struct_key = "type"

    largeur_chaussee_mini: int = 2  # per lane

    # --------------------------------------------------------------------------------------
    # route queries

    # base query, to only keep existing rows
    shared_query: str = 'etat_de_l_objet="En service"'

    # drop dfci rows
    route_dfci_query: str = " and (piste_dfci IS NULL OR NOT piste_dfci)"

    # drop rural rows, keep urban or not chemin and with an adress, used by urban parameter
    route_rural_query: str = " AND ((urbain) OR ((nature != 'Sentier') AND (nature!='Chemin')  AND (nature != 'Escalier') ) OR (nom_voie_ban_gauche IS NOT NULL) OR (nom_voie_ban_droite IS NOT NULL))"

    # --------------------------------------------------------------------------------------
    # other tables queries

    # query for restricted areas for walk : key is Geopackage table, value is a query
    restricted_query: dict[str, str] = field(
        default_factory=lambda: {
            "cimetiere": "",
            "zone_d_activite_ou_d_interet": ' and ((nature IN ("Hôpital", "Maison de retraite", "Stade", "Golf", "Hippodrome", "Université", "Parc des expositions", "Camping")) or (nature_detaillee ="Parc"))',
        }
    )

    # query for accessible areas for walk : key is Geopackage table, value is a query
    acces_query: dict[str, str] = field(
        default_factory=lambda: {
            "zone_d_activite_ou_d_interet": ' and (nature IN ("Carrière", "Déchèterie", "Enceinte militaire", "Sports mécaniques"))',
            "equipement_de_transport": ' and (nature = "Port") and ((nature_detaillee != "Port de plaisance") or (nature_detaillee IS NULL))',
            "aerodrome": ' and (nature = "Aérodrome")',
        }
    )

    # --------------------------------------------------------------------------------------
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

    # --------------------------------------------------------------------------------------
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

    # keys are column of type string list, values are the prefix to remove before converting to a list of ints
    str_list: dict[str, str] = field(
        default_factory=lambda: {
            "liens_vers_route_nommee": {
                "prefix": "ROUTENOMM",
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

    # Map value to Na : most common values should be Na so that they are not grouped in dict or arent meaningful for analysis
    map_na: dict[str, list[str] | float | bool] = field(
        default_factory=lambda: {
            "position_par_rapport_au_sol": ["0", "Gué ou radier"],
            "largeur_de_chaussee": 0,
            "type_autoroutier": False,
            "itineraire_vert": False,
            "chaussée_séparée": False,
            "urbain": False,
            "voie_centrale_banalisée": False,
            "péage": False,
            "gué": False,
            "controle": False,
        }
    )

    # create a boolean column based on one or many columns and values, replace by na
    bool_columns: dict[str, dict[str, list[str] | str]] = field(
        default_factory=lambda: {
            "type_autoroutier": {
                "nature": "Type autoroutier",
            },
            "chaussée_séparée": {
                "nature": ["Type autoroutier", "Route à 2 chaussées"],
            },
            "voie_centrale_banalisée": {
                "nature_de_la_restriction": "Chaussée à voie centrale banalisée",
            },
            "péage": {
                "acces_vehicule_leger": "A péage",
                "acces_pieton": "A péage",
            },
            "gué": {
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

    # prefixes for streets, no need to capitalize the first caracter, as it will be done in the finalization step. Used to identify street names in nom_collaboratif columns
    street_prefixes: list[str] = field(
        default_factory=lambda: [
            "Avenue",
            "Boulevard",
            "Rue",
            "Place",
            "Chemin",
            "Sentier",
            "Route",
            "Allée",
            "Allee",
            "Impasse",
            "Voie",
            "Passage",
            "Quai",
            "Traverse",
            "Promenade",
            "Crête",
            "Ancienne Route",
            "Ancienne route",
            "Ancien Chemin",
            "Ancien chemin",
        ]
    )

    # --------------------------------------------------------------------------------------
    # finalization of data

    # columns to drop
    drop_columns: list[str] = field(
        default_factory=lambda: [
            "nature_de_la_restriction",
            "vitesse_collaborative",
            "sens_de_circulation",
            "reserve_aux_bus",
            "sens_amenagement_cyclable_gauche",
            "sens_amenagement_cyclable_droit",
        ]
    )

    # columns to rename
    rename: dict[str, str] = field(
        default_factory=lambda: {
            "restriction_de_hauteur": "hauteur",
            "restriction_de_poids_total": "poids",
            "restriction_de_poids_par_essieu": "poids_essieu",
            "restriction_de_largeur": "largeur",
            "restriction_de_longueur": "longueur",
            "matieres_dangereuses_interdites": "matieres_dangereuses",
            "liens_vers_route_nommee": "routes_nommées",
            "liens_vers_itineraire_autre": "itinéraires",
        }
    )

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
            "nature_detaillee": {
                "Piste cyclable": "Piste",
                "Bande cyclable": "Bande",
                "Aménagement mixte hors voie verte": "Mixte",
                "Double sens cyclable non matérialisé": "Double sens",
                "Goulotte ou rampe": "Rampe",
            },
            "amenagement_cyclable_gauche": {
                "Piste cyclable": "Piste",
                "Piste cyclable bidi": "Piste bidi",
                "Piste cyclable contresens": "Piste contresens",
                "Bande cyclable": "Bande",
                "Bande cyclable bidi": "Bande bidi",
                "Bande cyclable contresens": "Bande contresens",
                "Aménagement mixte hors voie verte": "Mixte",
                "Aménagement mixte hors voie verte bidi": "Mixte bidi",
                "Aménagement mixte hors voie verte contresens": "Mixte contresens",
                "Double sens cyclable non matérialisé": "Double sens",
                "Goulotte ou rampe": "Rampe",
            },
            "amenagement_cyclable_droit": {
                "Piste cyclable": "Piste",
                "Bande cyclable": "Bande",
                "Aménagement mixte hors voie verte": "Mixte",
                "Double sens cyclable non matérialisé": "Double sens",
                "Goulotte ou rampe": "Rampe",
            },
        }
    )

    # --------------------------------------------------------------------------------------
    # merge linear arcs

    # Revers Gauche Droite column names when merging
    reverse_gauche_droite: dict[str, str] = field(
        default_factory=lambda: {
            "amenagement_cyclable_droit": "amenagement_cyclable_gauche",
            "amenagement_cyclable_gauche": "amenagement_cyclable_droit",
            "insee_commune_droite": "insee_commune_gauche",
            "insee_commune_gauche": "insee_commune_droite",
            # reversing swaps both the sides and the ends of the arc
            "borne_fin_droite": "borne_debut_gauche",
            "borne_debut_droite": "borne_fin_gauche",
            "borne_fin_gauche": "borne_debut_droite",
            "borne_debut_gauche": "borne_fin_droite",
            "identifiant_voie_ban_gauche": "identifiant_voie_ban_droite",
            "identifiant_voie_ban_droite": "identifiant_voie_ban_gauche",
        }
    )

    merge_restrictions: dict[str, list[str]] = field(
        default_factory=lambda: {
            "restriction": [
                "hauteur",
                "poids",
                "poids_essieu",
                "longueur",
                "largeur",
            ]
        }
    )

    merge_sided_cols: dict[str, str | dict[str, str]] = field(
        default_factory=lambda: {
            "ban": {
                "gauche": {
                    "identifiant_voie_ban_gauche": "identifiant",
                    "borne_debut_gauche": "borne_debut",
                    "borne_fin_gauche": "borne_fin",
                },
                "droite": {
                    "identifiant_voie_ban_droite": "identifiant",
                    "borne_debut_droite": "borne_debut",
                    "borne_fin_droite": "borne_fin",
                },
            },
            "commune": {
                "gauche": "insee_commune_gauche",
                "droite": "insee_commune_droite",
            },
            "amenagement_cyclable": {
                "gauche": "amenagement_cyclable_gauche",
                "droite": "amenagement_cyclable_droit",
            },
        }
    )

    # columns to aggregate in list of struct
    merge_to_struct: list[str] = field(
        default_factory=lambda: [
            "position_par_rapport_au_sol",
            "nombre_de_voies",
            "largeur_de_chaussee",
            "itineraire_vert",
            "urbain",
            "periode_de_fermeture",
            "matieres_dangereuses",
            "delestage",
            "type_autoroutier",
            "chaussée_séparée",
            "voie_centrale_banalisée",
            "péage",
            "gué",
            "controle",
            "hauteur",
            "poids",
            "poids_essieu",
            "longueur",
            "largeur",
            "amenagement_cyclable_gauche",
            "amenagement_cyclable_droit",
        ]
    )

    # --------------------------------------------------------------------------------------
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
        """Dissociate mergeid by unique columns, dont take into account na values"""
        return [self.nom_rue, self.nature_detaillee]

    def reverse_booleans(self) -> list[str]:
        return [self.dir_vl, self.dir_velo, self.dir_transit]

    def merge_aggregation(self) -> list[tuple[str, str]]:
        """Return a list of tuples for aggregation in groupby"""
        agg = [
            (
                self.source,
                "first",
            ),
            (self.target, "last"),
            ("importance", "min"),
            # BDTopo bounds: début is the first point of the geometry and fin the
            # last one, on both sides (digitizing direction)
            ("borne_debut_gauche", "first"),
            ("borne_fin_gauche", "last"),
            ("borne_debut_droite", "first"),
            ("borne_fin_droite", "last"),
            ("cleabs", "min"),
            ("insee_commune_gauche", "first"),
            ("insee_commune_droite", "first"),
            ("identifiant_voie_ban_gauche", "first"),
            ("identifiant_voie_ban_droite", "first"),
        ]

        cols = self.merge_unique_cols() + self.merge_unique_cols_no_na()
        agg.extend([(x, "first") for x in cols])

        return agg

    # --------------------------------------------------------------------------------------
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
            "forward": self.forward,
            "backward": self.backward,
            "bidi": self.bidi,
            "amenagement_cyclable": "amenagement_cyclable",
        }
        return attrs
