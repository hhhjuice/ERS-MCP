"""Expected published interfaces, independent of the registry under test."""

BASIC_TOOLS = {
    "rasterio_inspect_raster_metadata",
    "rasterio_read_raster_window", "pillow_render_raster_view", "rasterio_clip_raster_aoi",
    "affine_transform_coordinates", "rasterio_resample_raster_grid", "shapely_measure_geometries",
    "shapely_analyze_spatial_relations", "rasterio_convert_raster_vector",
    "shapely_validate_repair_geometries", "numpy_summarize_valid_pixels", "scipy_process_threshold_mask",
}
PERCEPTION_TOOLS = {"polyworld_extract_building_polygons", "pix2poly_list_models",
                    "pix2poly_extract_building_polygons", "flair_list_models", "flair_predict_land_cover",
                    "satmae_list_models", "satmae_classify_scene"}
ANALYSIS_TOOLS = {"p2net_list_models", "p2net_classify_ships", "drnet_detect_oriented_objects",
                  "roofmapnet_extract_roof_structure", "asd_detect_anomalies", "dpa_list_models",
                  "dpa_predict_land_cover", "fmow_list_models", "fmow_classify_land_use",
                  "samroad_extract_road_network", "prithvi_segment_anomalies",
                  "roofmaterial_classify_materials", "damagetriage_classify_buildings",
                  "mstar_sca_conet_classify_targets", "hifrd_segformer_segment_roof_materials",
                  "tornadonet_detect_building_damage",
                  "sgg_list_models", "sgg_predict_scene_graph"}
PRODUCTION_TOOLS = BASIC_TOOLS | PERCEPTION_TOOLS | ANALYSIS_TOOLS
