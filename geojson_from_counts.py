#!/usr/bin/env python3
"""
Generate GeoJSON from walnut count NDJSON and image GPS (EXIF).

Typically invoked automatically via ``walnut_detector.py --geojson`` after
inference. Can also be run standalone if counts NDJSON already exists.

How to run:
  python geojson_from_counts.py --image_dir path/to/images
  python geojson_from_counts.py --image_dir path/to/images --counts_file path/to/counts.ndjson
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from PIL import Image
from tqdm import tqdm


def stream_write_ndjson(stream_file, record: dict) -> None:
    """Append one JSON record and flush to disk immediately."""
    stream_file.write(json.dumps(record) + "\n")
    stream_file.flush()


def iter_ndjson_records(path: str):
    """Yield records from an NDJSON file (one JSON object per line)."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def make_walnut_feature(image_name: str, walnut_num: int, walnut_count: int, lon: float, lat: float) -> dict:
    """Build a single GeoJSON point feature for one walnut."""
    stem = Path(image_name).stem
    return {
        "type": "Feature",
        "properties": {
            "attachmentName": [],
            "attachmentPath": [],
            "color": "#40c4ff",
            "creationDate": datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "description": f"Walnut {walnut_num} of {walnut_count} from {image_name}",
            "fill": 1.0,
            "name": f"{stem} - Walnut {walnut_num}",
            "visualType": "ANNOTATION",
            "walnut_number": walnut_num,
            "total_walnuts_in_image": walnut_count,
            "image_name": image_name,
        },
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
    }


def get_decimal_from_dms(dms, ref):
    """Convert degrees, minutes, seconds to decimal degrees."""
    degrees = dms[0]
    minutes = dms[1] / 60.0
    seconds = dms[2] / 3600.0

    if ref in ["S", "W"]:
        degrees = -degrees
        minutes = -minutes
        seconds = -seconds

    return degrees + minutes + seconds


def get_exif_location(exifdata):
    """Extract GPS coordinates from EXIF data."""
    gps_tag_id = 34853

    if gps_tag_id not in exifdata:
        return None, None

    try:
        gps_data = exifdata.get_ifd(gps_tag_id)
    except Exception:
        return None, None

    if not gps_data:
        return None, None

    lat_ref = gps_data.get(1)
    lat_dms = gps_data.get(2)
    lat = None
    if lat_dms and lat_ref:
        if isinstance(lat_dms, tuple) and len(lat_dms) == 3:
            lat = get_decimal_from_dms(lat_dms, lat_ref)

    lon_ref = gps_data.get(3)
    lon_dms = gps_data.get(4)
    lon = None
    if lon_dms and lon_ref:
        if isinstance(lon_dms, tuple) and len(lon_dms) == 3:
            lon = get_decimal_from_dms(lon_dms, lon_ref)

    return lon, lat


def get_image_metadata(image_path):
    """Extract GPS coordinates from image EXIF."""
    try:
        image = Image.open(image_path)
        exifdata = image.getexif()
        if exifdata is None:
            return None, None
        return get_exif_location(exifdata)
    except Exception as e:
        print(f"Error reading {image_path}: {e}")
        return None, None


def generate_geojson(counts_file: str, image_dir: str) -> str:
    """Build GeoJSON with one point per walnut from a counts NDJSON stream."""
    image_dir = str(image_dir)
    dir_name = os.path.basename(image_dir.rstrip("/\\"))
    output_file = os.path.join(image_dir, f"{dir_name}_walnut_counts.geojson")
    missing_gps_file = os.path.join(image_dir, f"{dir_name}_missing_gps.ndjson")

    print(f"Reading counts stream: {counts_file}")
    print(f"Streaming GeoJSON to: {output_file}")

    geojson_header = (
        '{"type":"FeatureCollection","name":"Walnut Counts","crs":{"type":"name",'
        '"properties":{"name":"urn:ogc:def:crs:OGC:1.3:CRS84"}},"features":['
    )

    processed_images = 0
    images_with_gps = 0
    missing_coords_count = 0
    total_walnuts = 0
    first_feature = True

    with open(output_file, "w", encoding="utf-8") as geo_out, open(
        missing_gps_file, "w", encoding="utf-8"
    ) as missing_out:
        geo_out.write(geojson_header)

        for record in tqdm(iter_ndjson_records(counts_file), desc="Building GeoJSON"):
            image_name = record["image"]
            walnut_count = record.get("predicted_count", 0)
            processed_images += 1
            image_path = os.path.join(image_dir, image_name)

            lon, lat = get_image_metadata(image_path)
            if lon is None or lat is None:
                missing_coords_count += 1
                stream_write_ndjson(
                    missing_out, {"image": image_name, "predicted_count": walnut_count}
                )
                continue

            images_with_gps += 1
            for walnut_num in range(1, walnut_count + 1):
                feature = make_walnut_feature(image_name, walnut_num, walnut_count, lon, lat)
                if not first_feature:
                    geo_out.write(",")
                geo_out.write(json.dumps(feature))
                first_feature = False
                total_walnuts += 1

            geo_out.flush()

        geo_out.write("]}")
        geo_out.flush()

    print(f"\nImages in counts stream: {processed_images}")
    print(f"Images with GPS coordinates: {images_with_gps}")
    print(f"Images without GPS coordinates: {missing_coords_count}")
    print(f"Total walnut points: {total_walnuts}")
    print(f"Output saved to: {output_file}")
    if missing_coords_count:
        print(f"Missing GPS log: {missing_gps_file}")

    return output_file


def default_counts_file(image_dir: str) -> str:
    dir_name = os.path.basename(str(image_dir).rstrip("/\\"))
    return os.path.join(image_dir, f"{dir_name}_image_counts.ndjson")


def counts_ndjson_path(image_dir: str, output_dir: str | None = None) -> str:
    """Preferred NDJSON path: output_dir if set, else alongside images."""
    base = output_dir if output_dir else image_dir
    dir_name = os.path.basename(str(image_dir).rstrip("/\\"))
    return os.path.join(base, f"{dir_name}_image_counts.ndjson")


def write_image_counts_ndjson(results: list[dict], counts_file: str) -> str:
    """Write per-image detection counts for downstream GeoJSON export.

    Each result dict must include ``image_path`` and ``num_walnuts`` (as produced
    by ``WalnutDetector.process_image``).
    """
    os.makedirs(os.path.dirname(counts_file) or ".", exist_ok=True)
    with open(counts_file, "w", encoding="utf-8") as handle:
        for result in results:
            image_name = os.path.basename(result["image_path"])
            record = {
                "image": image_name,
                "predicted_count": int(result.get("num_walnuts", 0)),
            }
            stream_write_ndjson(handle, record)
    return counts_file


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate GeoJSON from walnut count NDJSON and image GPS"
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        required=True,
        help="Directory containing source images (with EXIF GPS)",
    )
    parser.add_argument(
        "--counts_file",
        type=str,
        default=None,
        help="Path to counts NDJSON (default: {image_dir}/{folder}_image_counts.ndjson)",
    )
    args = parser.parse_args()

    counts_file = args.counts_file or default_counts_file(args.image_dir)
    if not os.path.exists(counts_file):
        print(f"Counts file not found: {counts_file}")
        return 1

    generate_geojson(counts_file, args.image_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
