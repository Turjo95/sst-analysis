
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

def read_sst(filename):
    ds = xr.open_dataset(filename)
    return ds['sst'].values

def _time_to_decimal_years(time_values) -> np.ndarray:
    t = np.asarray(time_values)
    if np.issubdtype(t.dtype, np.datetime64):
        t_days = t.astype('datetime64[D]')
        years = t_days.astype('datetime64[Y]').astype(int) + 1970
        start_of_year = (t_days.astype('datetime64[Y]')).astype('datetime64[D]')
        day_of_year = (t_days - start_of_year).astype(int)
        next_year_start = (start_of_year.astype('datetime64[Y]') + 1).astype('datetime64[D]')
        days_in_year = (next_year_start - start_of_year).astype(int)
        return years + (day_of_year / days_in_year)
    import pandas as pd
    ts = pd.to_datetime(np.array(t).astype(str))
    years = ts.year.values
    doy = (ts.dayofyear - 1).values
    days_in_year = np.array([366 if ((y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)) else 365 for y in years])
    return years + (doy / days_in_year)

def load_time(nc_path: str):
    ds = xr.open_dataset(nc_path)
    t = ds["time"].values
    if np.issubdtype(t.dtype, np.datetime64):
        return t
    import pandas as pd
    return pd.to_datetime(np.array(t).astype(str)).values

def extract_timeseries(nc_path: str, lat: float, lon: float, var: str = "sst"):
    ds = xr.open_dataset(nc_path)
    da = ds[var].sel(lat=lat, lon=lon, method="nearest")
    return da.values

def global_linear_trend(
    nc_path: str,
    var: str = "sst",
    min_samples: int = 24,
    trend_units: str = "per_decade",
    return_intercept: bool = False,
):
    ds = xr.open_dataset(nc_path)
    da = ds[var].transpose("time", "lat", "lon")
    data = da.values
    time_vals = ds["time"].values
    t_year = _time_to_decimal_years(time_vals)

    t3 = t_year[:, None, None]

    valid = np.isfinite(data)
    n = valid.sum(axis=0).astype(float)

    y_masked = np.where(valid, data, 0.0)
    S_y  = y_masked.sum(axis=0)
    S_t  = (np.where(valid, t3, 0.0)).sum(axis=0)
    S_ty = (np.where(valid, t3 * y_masked, 0.0)).sum(axis=0)
    S_t2 = (np.where(valid, t3 * t3, 0.0)).sum(axis=0)

    denom = (n * S_t2) - (S_t ** 2)
    with np.errstate(invalid='ignore', divide='ignore'):
        slope_per_year = ((n * S_ty) - (S_t * S_y)) / denom

    if return_intercept:
        intercept = np.where(n > 0, (S_y - slope_per_year * S_t) / n, np.nan)

    slope_per_year = np.where(n >= min_samples, slope_per_year, np.nan)
    if return_intercept:
        intercept = np.where(n >= min_samples, intercept, np.nan)

    if trend_units == "per_decade":
        slope = slope_per_year * 10.0
    elif trend_units == "per_year":
        slope = slope_per_year
    else:
        raise ValueError("trend_units must be 'per_year' or 'per_decade'")

    count = n.astype(int)
    if return_intercept:
        return slope, intercept, count, ds["lat"].values, ds["lon"].values
    else:
        return slope, count, ds["lat"].values, ds["lon"].values

def plot_warming_rate_map(
    slope_map: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    vabs: float = None,
    title: str = "SST linear trend",
    units: str = "°C/yr",
    cmap: str = "bwr",
    show_colorbar: bool = True,
    figsize=(12, 5),
    aspect="auto",
):
    lon = np.asarray(lons)
    lat = np.asarray(lats)
    data = np.asarray(slope_map)

    lat_ascending = lat[1] > lat[0] if lat.size > 1 else True
    extent = (lon.min(), lon.max(), lat.min(), lat.max())
    origin = "lower" if lat_ascending else "upper"

    if vabs is None:
        finite = np.isfinite(data)
        if not np.any(finite):
            vabs = 1.0
        else:
            p = np.nanpercentile(np.abs(data[finite]), 98.0)
            vabs = 1.0 if not np.isfinite(p) or p == 0 else float(p)

    plt.figure(figsize=figsize)
    plt.imshow(
        data, origin=origin, extent=extent, cmap=cmap,
        vmin=-vabs, vmax=+vabs, aspect=aspect
    )
    plt.title(f"{title} ({units})")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    if show_colorbar:
        cb = plt.colorbar()
        cb.set_label(units)
    plt.tight_layout()
    return plt.gca()

def compute_and_plot_global_trend(
    nc_path: str,
    var: str = "sst",
    min_samples: int = 24,
    trend_units: str = "per_year",
    vabs: float = None,
    title: str = "COBE SST linear trend",
    figsize=(12,5),
    aspect="auto",
):
    slope, count, lats, lons = global_linear_trend(
        nc_path=nc_path,
        var=var,
        min_samples=min_samples,
        trend_units=trend_units,
        return_intercept=False,
    )
    units = "°C/yr" if trend_units == "per_year" else "°C/decade"
    plot_warming_rate_map(slope, lats, lons, vabs=vabs, title=title, units=units, figsize=figsize, aspect=aspect)
    return slope, count, lats, lons
