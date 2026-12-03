# -*- coding: utf-8 -*-
"""Build WGS84 (EPSG:4326) geospatial feature layers via local ArcGIS 10.8 arcpy
and export georeferenced real Esri World Imagery / Shaded Relief rasters in WGS84."""
import json
import os
import urllib2
import arcpy

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
ASSETS = os.path.join(ROOT, "v11_assets")
GIS_OUT = os.path.join(ROOT, "v12_gis_wgs84")
if not os.path.exists(GIS_OUT):
    os.makedirs(GIS_OUT)

arcpy.env.overwriteOutput = True
WGS84 = arcpy.SpatialReference(4326)


def csv_to_wgs84_shp(csv_path, lon_col, lat_col, out_name):
    out_shp = os.path.join(GIS_OUT, out_name)
    if arcpy.Exists(out_shp):
        arcpy.Delete_management(out_shp)
    lyr = "tmp_" + out_name.replace(".shp", "")
    if arcpy.Exists(lyr):
        arcpy.Delete_management(lyr)
    arcpy.MakeXYEventLayer_management(csv_path, lon_col, lat_col, lyr, WGS84)
    arcpy.CopyFeatures_management(lyr, out_shp)
    arcpy.Delete_management(lyr)
    desc = arcpy.Describe(out_shp)
    cnt = int(arcpy.GetCount_management(out_shp).getOutput(0))
    assert desc.spatialReference.factoryCode == 4326, "Expected EPSG:4326!"
    print("[ARCPY WGS84 OK] %s -> %d features, CRS=%s (EPSG:%d)" % (
        out_name, cnt, desc.spatialReference.name, desc.spatialReference.factoryCode
    ))
    return out_shp


def main():
    print("ArcGIS version:", arcpy.GetInstallInfo()["Version"])
    # 1. Build WGS84 shapefiles for all core study cohorts directly via arcpy
    csv_to_wgs84_shp(os.path.join(DATA, "v11_global_map.csv"), "lon", "lat", "global_722_lakes_wgs84.shp")
    csv_to_wgs84_shp(os.path.join(ASSETS, "pde_22lakes_calibrated_manifest.csv"), "lon", "lat", "pde_22_lakes_wgs84.shp")
    csv_to_wgs84_shp(os.path.join(ASSETS, "unseen16_validation", "unseen16_manifest.csv"), "lon", "lat", "unseen_16_lakes_wgs84.shp")
    csv_to_wgs84_shp(os.path.join(DATA, "v11_nz_lakes_summary_clean.csv"), "lon", "lat", "nz_lakes_wgs84.shp")

    # 2. Compute exact WGS84 geodesic distance between Lake Rotoiti & Lake Rotoma via arcpy Geometry
    p_rotoiti = arcpy.PointGeometry(arcpy.Point(176.415429, -38.036877), WGS84)
    p_rotoma = arcpy.PointGeometry(arcpy.Point(176.585597, -38.049300), WGS84)
    angle, dist_m = p_rotoiti.angleAndDistanceTo(p_rotoma, "GEODESIC")
    print("[ARCPY GEODESIC] Rotoiti <-> Rotoma WGS84 geodesic distance = %.4f km (bearing %.1f deg)" % (dist_m / 1000.0, angle))

    # 3. Fetch real WGS84 (EPSG:4326) satellite imagery & terrain hillshade for publication maps
    layers = [
        {
            "name": "world_shaded_relief_wgs84",
            "service": "World_Shaded_Relief",
            "bbox": [-180.0, -64.0, 180.0, 76.0],
            "size": [2400, 1000],
        },
        {
            "name": "sat_swiss_alpine_wgs84",
            "service": "World_Imagery",
            "bbox": [6.40, 45.75, 9.30, 47.35],
            "size": [1200, 860],
        },
        {
            "name": "sat_nz_rotorua_taupo_wgs84",
            "service": "World_Imagery",
            "bbox": [175.60, -38.95, 176.75, -37.90],
            "size": [1100, 1050],
        },
        {
            "name": "sat_biwa_japan_wgs84",
            "service": "World_Imagery",
            "bbox": [135.75, 34.95, 136.45, 35.55],
            "size": [1050, 900],
        },
        {
            "name": "topo_swiss_alpine_wgs84",
            "service": "World_Terrain_Base",
            "bbox": [6.40, 45.75, 9.30, 47.35],
            "size": [1200, 860],
        },
    ]

    meta_out = {"crs": "EPSG:4326", "rotoiti_rotoma_geodesic_km": round(dist_m / 1000.0, 4), "rasters": {}}
    for item in layers:
        bb = item["bbox"]
        sz = item["size"]
        url_json = (
            "https://server.arcgisonline.com/ArcGIS/rest/services/%s/MapServer/export"
            "?bbox=%.4f,%.4f,%.4f,%.4f&bboxSR=4326&imageSR=4326&size=%d,%d&format=png32&f=json"
        ) % (item["service"], bb[0], bb[1], bb[2], bb[3], sz[0], sz[1])
        req_j = urllib2.Request(url_json, headers={"User-Agent": "OxyStrata-ArcPy-WGS84/1.0"})
        resp = json.loads(urllib2.urlopen(req_j, timeout=45).read())
        ext = resp["extent"]
        actual_bb = [float(ext["xmin"]), float(ext["ymin"]), float(ext["xmax"]), float(ext["ymax"])]
        actual_sz = [int(resp.get("width", sz[0])), int(resp.get("height", sz[1]))]
        img_req = urllib2.Request(resp["href"], headers={"User-Agent": "OxyStrata-ArcPy-WGS84/1.0"})
        img_bytes = urllib2.urlopen(img_req, timeout=45).read()
        out_png = os.path.join(GIS_OUT, item["name"] + ".png")
        with open(out_png, "wb") as f:
            f.write(img_bytes)
        px_x = (actual_bb[2] - actual_bb[0]) / float(actual_sz[0])
        px_y = -(actual_bb[3] - actual_bb[1]) / float(actual_sz[1])
        pgw_path = os.path.join(GIS_OUT, item["name"] + ".pgw")
        with open(pgw_path, "w") as f:
            f.write("%.10f\n0.0\n0.0\n%.10f\n%.10f\n%.10f\n" % (px_x, px_y, actual_bb[0] + px_x / 2.0, actual_bb[3] + px_y / 2.0))
        try:
            arcpy.DefineProjection_management(out_png, WGS84)
        except Exception as ex:
            print("  (note DefineProjection png:", ex, ")")
        meta_out["rasters"][item["name"]] = {
            "file": "v12_gis_wgs84/" + item["name"] + ".png",
            "requested_bbox": bb,
            "bbox": actual_bb,
            "size": actual_sz,
            "service": item["service"],
        }
        print("[SATELLITE WGS84 OK] %s -> %.1f KB, actual_bbox=%s" % (item["name"], len(img_bytes) / 1024.0, [round(v, 4) for v in actual_bb]))

    # Remove ArcGIS local-path .xml sidecars so zero machine-specific paths remain in release
    for fn in os.listdir(GIS_OUT):
        if fn.endswith(".xml"):
            try:
                os.remove(os.path.join(GIS_OUT, fn))
            except Exception:
                pass

    with open(os.path.join(GIS_OUT, "wgs84_metadata.json"), "w") as f:
        json.dump(meta_out, f, indent=2)
    print("All arcpy WGS84 layers and satellite rasters built successfully.")


if __name__ == "__main__":
    main()
