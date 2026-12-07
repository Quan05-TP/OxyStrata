# -*- coding: utf-8 -*-
"""Build WGS84 (EPSG:4326) geospatial feature layers via local ArcGIS 10.8 arcpy
for the NG85 150-lake global cohort, 16 Phase-1 observational physical lakes, and 5 HF buoy lakes,
and export georeferenced real Esri World Imagery / Shaded Relief WGS84 rasters."""
import json
import os
import urllib2
import arcpy

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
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
    csv_to_wgs84_shp(os.path.join(DATA, "ng90_cohort_280lakes_global.csv"), "lon", "lat", "ng90_cohort_280lakes_wgs84.shp")
    csv_to_wgs84_shp(os.path.join(DATA, "ng90_repaired_probe_139lakes_gis.csv"), "lon", "lat", "ng90_repaired_probe_139lakes_wgs84.shp")
    csv_to_wgs84_shp(os.path.join(DATA, "ng85_phase1_16lakes_gis.csv"), "lon", "lat", "ng85_phase1_16lakes_wgs84.shp")
    csv_to_wgs84_shp(os.path.join(DATA, "ng85_phase2a_5buoys_gis.csv"), "lon", "lat", "ng85_phase2a_5buoys_wgs84.shp")

    # Fetch real WGS84 (EPSG:4326) Esri World Shaded Relief (global) + Esri World Imagery (focal satellite insets!)
    layers = [
        {
            "name": "ng85_world_shaded_relief_wgs84",
            "service": "World_Shaded_Relief",
            "bbox": [-180.0, -56.0, 180.0, 76.0],
            "size": [2400, 1000],
        },
        {
            "name": "ng85_sat_wisconsin_ntl_wgs84",
            "service": "World_Imagery",
            "bbox": [-90.15, 45.75, -89.20, 46.28],
            "size": [1100, 760],
        },
        {
            "name": "ng85_sat_arctic_fennoscandia_wgs84",
            "service": "World_Imagery",
            "bbox": [20.40, 68.75, 21.80, 69.50],
            "size": [1100, 760],
        },
        {
            "name": "ng85_sat_taupo_nz_wgs84",
            "service": "World_Imagery",
            "bbox": [175.60, -39.05, 176.25, -38.55],
            "size": [1100, 860],
        },
    ]

    meta_out = {"crs": "EPSG:4326", "rasters": {}}
    for item in layers:
        bb = item["bbox"]
        sz = item["size"]
        url_json = (
            "https://server.arcgisonline.com/ArcGIS/rest/services/%s/MapServer/export"
            "?bbox=%.4f,%.4f,%.4f,%.4f&bboxSR=4326&imageSR=4326&size=%d,%d&format=png32&f=json"
        ) % (item["service"], bb[0], bb[1], bb[2], bb[3], sz[0], sz[1])
        req_j = urllib2.Request(url_json, headers={"User-Agent": "OxyStrata-NG85-ArcPy-WGS84/1.0"})
        resp = json.loads(urllib2.urlopen(req_j, timeout=45).read())
        ext = resp["extent"]
        actual_bb = [float(ext["xmin"]), float(ext["ymin"]), float(ext["xmax"]), float(ext["ymax"])]
        actual_sz = [int(resp.get("width", sz[0])), int(resp.get("height", sz[1]))]
        img_req = urllib2.Request(resp["href"], headers={"User-Agent": "OxyStrata-NG85-ArcPy-WGS84/1.0"})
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

    # Strip ArcGIS local-path .xml sidecars so zero machine-specific paths remain in release
    for fn in os.listdir(GIS_OUT):
        if fn.endswith(".xml"):
            try:
                os.remove(os.path.join(GIS_OUT, fn))
            except Exception:
                pass

    with open(os.path.join(GIS_OUT, "ng85_wgs84_metadata.json"), "w") as f:
        json.dump(meta_out, f, indent=2)
    print("All NG85 arcpy WGS84 shapefiles and real Esri satellite rasters built successfully.")


if __name__ == "__main__":
    main()
