from pathlib import Path

import numpy as np
import rasterio
import xarray as xr

from .bathymetry import BathymetryDataSource, BathymetryRequest


class GEBCOBathymetrySource(BathymetryDataSource):
    """Read regional GEBCO bathymetry and optional TID from NetCDF or GeoTIFF."""

    def __init__(
        self,
        file_path: str | Path,
        dataset_version: str = "unspecified",
        tid_file_path: str | Path | None = None,
    ):
        self.file_path = Path(file_path)
        self.dataset_version = dataset_version
        self.tid_file_path = Path(tid_file_path) if tid_file_path else None

    def fetch(self, request: BathymetryRequest) -> xr.Dataset:
        """Load GEBCO bathymetry and optional TID for a requested region."""

        if not self.file_path.is_file():
            raise FileNotFoundError(f"GEBCO dataset not found: {self.file_path}")

        if self.tid_file_path and not self.tid_file_path.is_file():
            raise FileNotFoundError(
                f"GEBCO TID dataset not found: {self.tid_file_path}"
            )

        if self.file_path.suffix.lower() in {".tif", ".tiff"}:
            return self._fetch_geotiff(request)

        return self._fetch_netcdf(request)

    def _fetch_netcdf(self, request: BathymetryRequest) -> xr.Dataset:
        """Load the existing NetCDF source format."""

        with xr.open_dataset(self.file_path, engine="scipy") as source:
            longitude_name = self._find_coordinate(source, ("lon", "longitude"))
            latitude_name = self._find_coordinate(source, ("lat", "latitude"))
            elevation_name = self._find_elevation_variable(
                source, longitude_name, latitude_name
            )

            dataset = source[[elevation_name]].rename(
                {
                    longitude_name: "longitude",
                    latitude_name: "latitude",
                    elevation_name: "elevation_m",
                }
            )

            dataset = dataset.sortby("longitude").sortby("latitude")

            source_longitude = dataset.longitude.values.copy()
            source_latitude = dataset.latitude.values.copy()

            longitude = dataset.longitude.values
            latitude = dataset.latitude.values

            if longitude.size < 2 or latitude.size < 2:
                raise ValueError(
                    "The GEBCO grid must contain at least two "
                    "coordinates along each spatial dimension."
                )

            self._validate_grid_coverage(longitude, latitude, request)

            dataset = dataset.sel(
                longitude=slice(request.west, request.east),
                latitude=slice(request.south, request.north),
            ).load()

            self._validate_selected_grid(dataset)

            elevation = dataset["elevation_m"].values

            if not np.isfinite(elevation).any():
                raise ValueError(
                    "The selected GEBCO region contains no finite elevation values."
                )

            dataset["elevation_m"].attrs.update(
                {
                    "units": source[elevation_name].attrs.get("units", "m"),
                    "source_variable": elevation_name,
                }
            )

            dataset.attrs.update(source.attrs)
            dataset.attrs.update(
                {
                    "provider": "GEBCO",
                    "source_dataset_id": "GEBCO",
                    "source_dataset_version": self.dataset_version,
                    "source_version": source.attrs.get("source", self.dataset_version),
                    "source_file_path": str(self.file_path),
                    "vertical_reference": source.attrs.get(
                        "vertical_datum",
                        source[elevation_name].attrs.get(
                            "standard_name", "unspecified"
                        ),
                    ),
                    "vertical_crs": source.attrs.get(
                        "geospatial_bounds_vertical_crs",
                        "unspecified",
                    ),
                    "elevation_positive": source.attrs.get(
                        "geospatial_vertical_positive",
                        "unspecified",
                    ),
                    "license": source.attrs.get("license", "unspecified"),
                }
            )

        if self.tid_file_path:
            tid_dataset = self._fetch_tid_netcdf(
                request=request,
                source_longitude=source_longitude,
                source_latitude=source_latitude,
                expected_longitude=dataset.longitude.values,
                expected_latitude=dataset.latitude.values,
            )
            dataset["tid"] = tid_dataset["tid"]
            dataset["tid"].attrs.update(tid_dataset["tid"].attrs)
            dataset.attrs["tid_source_file_path"] = str(self.tid_file_path)

        return dataset

    def _fetch_geotiff(self, request: BathymetryRequest) -> xr.Dataset:
        """Read a north-up EPSG:4326 elevation GeoTIFF."""

        elevation, longitude, latitude, signature, tags = self._read_geotiff(
            self.file_path,
            "elevation",
        )

        self._validate_grid_coverage(longitude, latitude, request)

        dataset = xr.Dataset(
            data_vars={
                "elevation_m": (
                    ("latitude", "longitude"),
                    elevation,
                    {
                        "units": "m",
                        "source_variable": "elevation",
                    },
                )
            },
            coords={
                "longitude": longitude,
                "latitude": latitude,
            },
            attrs={
                "provider": "GEBCO",
                "source_dataset_id": "GEBCO",
                "source_dataset_version": self.dataset_version,
                "source_version": self.dataset_version,
                "source_file_path": str(self.file_path),
                "source_raster_driver": "GTiff",
                "source_raster_area_or_point": tags.get("AREA_OR_POINT", "unspecified"),
                "vertical_reference": tags.get("VERTICAL_DATUM", "Mean Sea Level"),
                "vertical_crs": tags.get("VERTICAL_CRS", "unspecified"),
                "elevation_positive": "up",
                "license": tags.get(
                    "LICENSE",
                    "GEBCO public domain subject to its terms and disclaimer",
                ),
            },
        )

        dataset = dataset.sel(
            longitude=slice(request.west, request.east),
            latitude=slice(request.south, request.north),
        )

        self._validate_selected_grid(dataset)

        if not np.isfinite(dataset.elevation_m.values).any():
            raise ValueError(
                "The selected GEBCO region contains no finite elevation values."
            )

        if self.tid_file_path:
            tid, tid_longitude, tid_latitude, tid_signature, tid_tags = (
                self._read_geotiff(self.tid_file_path, "TID")
            )

            if tid_signature != signature:
                raise ValueError(
                    "GEBCO TID GeoTIFF CRS, transform or dimensions "
                    "do not match the elevation GeoTIFF."
                )

            if not (
                np.array_equal(tid_longitude, longitude)
                and np.array_equal(tid_latitude, latitude)
            ):
                raise ValueError(
                    "GEBCO TID GeoTIFF coordinates do not match bathymetry."
                )

            tid_dataset = xr.Dataset(
                data_vars={
                    "tid": (
                        ("latitude", "longitude"),
                        tid,
                        {"source_variable": "TID"},
                    )
                },
                coords={
                    "longitude": tid_longitude,
                    "latitude": tid_latitude,
                },
            ).sel(
                longitude=slice(request.west, request.east),
                latitude=slice(request.south, request.north),
            )

            if not (
                np.array_equal(
                    tid_dataset.longitude.values,
                    dataset.longitude.values,
                )
                and np.array_equal(
                    tid_dataset.latitude.values,
                    dataset.latitude.values,
                )
            ):
                raise ValueError(
                    "Selected GEBCO TID coordinates do not match bathymetry."
                )

            tid_values = tid_dataset.tid.values

            if not np.isfinite(tid_values).all():
                raise ValueError("GEBCO TID data contains non-finite values.")

            if not np.equal(tid_values, np.floor(tid_values)).all():
                raise ValueError("GEBCO TID classifications must be integers.")

            dataset["tid"] = (
                ("latitude", "longitude"),
                tid_values.astype(np.int16),
            )
            dataset["tid"].attrs.update(
                {
                    "long_name": "GEBCO Type Identifier",
                    "source_variable": "TID",
                    "source_raster_area_or_point": tid_tags.get(
                        "AREA_OR_POINT", "unspecified"
                    ),
                }
            )
            dataset.attrs["tid_source_file_path"] = str(self.tid_file_path)

        return dataset

    @staticmethod
    def _read_geotiff(
        path: Path,
        variable_name: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple, dict]:
        """Read a single-band north-up geographic GeoTIFF.

        Raster rows are north-to-south. Returned arrays and coordinates are
        flipped into ascending latitude order for consistent xarray handling.
        Masked/nodata cells become NaN. Zero remains a valid value, especially
        for GEBCO TID classifications.
        """

        with rasterio.open(path) as source:
            if source.count != 1:
                raise ValueError(
                    f"GEBCO {variable_name} GeoTIFF must contain exactly one band."
                )

            if source.crs is None or source.crs.to_epsg() != 4326:
                raise ValueError(f"GEBCO {variable_name} GeoTIFF must use EPSG:4326.")

            transform = source.transform

            if (
                not np.isclose(transform.b, 0.0)
                or not np.isclose(transform.d, 0.0)
                or transform.a <= 0
                or transform.e >= 0
            ):
                raise ValueError(
                    f"GEBCO {variable_name} GeoTIFF must be north-up "
                    "with positive longitude and negative latitude pixel sizes."
                )

            width = source.width
            height = source.height

            longitude = (
                transform.c + (np.arange(width, dtype=np.float64) + 0.5) * transform.a
            )
            latitude_descending = (
                transform.f + (np.arange(height, dtype=np.float64) + 0.5) * transform.e
            )

            values = np.ma.asarray(
                source.read(1, masked=True),
                dtype=np.float64,
            )
            values = np.asarray(
                np.ma.filled(values, np.nan),
                dtype=np.float64,
            )

            tags = source.tags()
            signature = (
                source.crs.to_wkt(),
                tuple(transform),
                width,
                height,
            )

        latitude = latitude_descending[::-1].copy()
        values = np.flipud(values)

        if (
            not np.isfinite(longitude).all()
            or not np.isfinite(latitude).all()
            or np.any(np.diff(longitude) <= 0)
            or np.any(np.diff(latitude) <= 0)
        ):
            raise ValueError(
                f"GEBCO {variable_name} GeoTIFF has invalid spatial coordinates."
            )

        return values, longitude, latitude, signature, tags

    def _fetch_tid_netcdf(
        self,
        request: BathymetryRequest,
        source_longitude: np.ndarray,
        source_latitude: np.ndarray,
        expected_longitude: np.ndarray,
        expected_latitude: np.ndarray,
    ) -> xr.Dataset:
        """Load NetCDF TID classifications and verify grid alignment."""

        with xr.open_dataset(self.tid_file_path, engine="scipy") as source:
            longitude_name = self._find_coordinate(source, ("lon", "longitude"))
            latitude_name = self._find_coordinate(source, ("lat", "latitude"))
            tid_name = self._find_tid_variable(source, longitude_name, latitude_name)

            dataset = source[[tid_name]].rename(
                {
                    longitude_name: "longitude",
                    latitude_name: "latitude",
                    tid_name: "tid",
                }
            )

            dataset = dataset.sortby("longitude").sortby("latitude")

            if not np.array_equal(dataset.longitude.values, source_longitude):
                raise ValueError(
                    "GEBCO TID longitude coordinates do not match bathymetry."
                )

            if not np.array_equal(dataset.latitude.values, source_latitude):
                raise ValueError(
                    "GEBCO TID latitude coordinates do not match bathymetry."
                )

            dataset = dataset.sel(
                longitude=slice(request.west, request.east),
                latitude=slice(request.south, request.north),
            ).load()

            if not np.array_equal(dataset.longitude.values, expected_longitude):
                raise ValueError(
                    "Selected GEBCO TID longitudes do not match bathymetry."
                )

            if not np.array_equal(dataset.latitude.values, expected_latitude):
                raise ValueError(
                    "Selected GEBCO TID latitudes do not match bathymetry."
                )

            tid_values = dataset.tid.values

            if not np.isfinite(tid_values).all():
                raise ValueError("GEBCO TID data contains non-finite values.")

            if not np.equal(tid_values, np.floor(tid_values)).all():
                raise ValueError("GEBCO TID classifications must be integers.")

            dataset["tid"] = dataset["tid"].astype(np.int16)
            dataset["tid"].attrs.update(source[tid_name].attrs)
            dataset["tid"].attrs["source_variable"] = tid_name

        return dataset

    @staticmethod
    def _validate_grid_coverage(
        longitude: np.ndarray,
        latitude: np.ndarray,
        request: BathymetryRequest,
    ) -> None:
        """Ensure the requested region is covered by source grid cells."""

        longitude_resolution = float(np.median(np.abs(np.diff(longitude))))
        latitude_resolution = float(np.median(np.abs(np.diff(latitude))))

        coordinate_tolerance = 1e-10

        grid_west = longitude.min() - longitude_resolution / 2
        grid_east = longitude.max() + longitude_resolution / 2
        grid_south = latitude.min() - latitude_resolution / 2
        grid_north = latitude.max() + latitude_resolution / 2

        if (
            request.west < grid_west - coordinate_tolerance
            or request.east > grid_east + coordinate_tolerance
            or request.south < grid_south - coordinate_tolerance
            or request.north > grid_north + coordinate_tolerance
        ):
            raise ValueError("The requested region extends beyond the GEBCO grid.")

    @staticmethod
    def _validate_selected_grid(dataset: xr.Dataset) -> None:
        if dataset.sizes["longitude"] < 2:
            raise ValueError(
                "The selected region contains fewer than two longitude coordinates."
            )

        if dataset.sizes["latitude"] < 2:
            raise ValueError(
                "The selected region contains fewer than two latitude coordinates."
            )

    @staticmethod
    def _find_coordinate(
        dataset: xr.Dataset,
        candidates: tuple[str, ...],
    ) -> str:
        for name in candidates:
            if name in dataset.coords and dataset[name].ndim == 1:
                return name

        raise ValueError(
            f"GEBCO dataset is missing a supported coordinate: {', '.join(candidates)}."
        )

    @staticmethod
    def _find_elevation_variable(
        dataset: xr.Dataset,
        longitude_name: str,
        latitude_name: str,
    ) -> str:
        expected_dimensions = {longitude_name, latitude_name}

        for name in ("elevation", "elev", "Band1"):
            if (
                name in dataset.data_vars
                and set(dataset[name].dims) == expected_dimensions
            ):
                return name

        raise ValueError(
            "GEBCO dataset does not contain a supported elevation "
            "variable with the expected spatial dimensions."
        )

    @staticmethod
    def _find_tid_variable(
        dataset: xr.Dataset,
        longitude_name: str,
        latitude_name: str,
    ) -> str:
        expected_dimensions = {longitude_name, latitude_name}

        if (
            "tid" in dataset.data_vars
            and set(dataset["tid"].dims) == expected_dimensions
        ):
            return "tid"

        raise ValueError(
            "GEBCO TID dataset does not contain a TID variable "
            "with the expected spatial dimensions."
        )
