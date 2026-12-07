"""Ingest and normalize source data without storing private features in results."""
import io
import json
import os
from pathlib import Path
import shutil
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZipFile
import numpy as np
import pandas as pd

KNOWN = {
 "retail.xlsx":"https://archive.ics.uci.edu/static/public/352/online+retail.zip",
 "grid.csv":"https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv",
 "weather.json":"https://archive-api.open-meteo.com/v1/archive?latitude=52.52&longitude=13.41&start_date=2018-01-01&end_date=2019-12-31&hourly=temperature_2m&timezone=UTC",
 "hotel.csv":"https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv",
 "olist.zip":"https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce",
 "wikimedia-response.txt":"https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/en.wikipedia.org/all-access/user/hourly/2026100100/2026113023"
}
QUERY={"$select":"transit_timestamp,station_complex_id,sum(ridership) as riders","$where":"station_complex_id in ('611','607','610','602') and transit_timestamp between '2024-01-01T00:00:00' and '2024-12-31T23:00:00'","$group":"transit_timestamp,station_complex_id","$order":"transit_timestamp,station_complex_id","$limit":"50000"}
KNOWN["transit.csv"]="https://data.ny.gov/resource/wujg-7c2s.csv?"+urlencode(QUERY)

def get(name):
    root=Path(os.environ.get("PORTFOLIO_DATA","data"))
    root.mkdir(parents=True, exist_ok=True)
    path=root/name
    if not path.exists():
        partial=path.with_suffix(path.suffix+".partial")
        req=Request(KNOWN[name],headers={"User-Agent":"StandaloneDataSciencePortfolio/1.0 (public research)"})
        with urlopen(req,timeout=90) as response, partial.open("wb") as out:
            shutil.copyfileobj(response,out)
        partial.replace(path)
    return path

def retail():
    with ZipFile(get("retail.xlsx")) as z:
        a=pd.read_excel(io.BytesIO(z.read("Online Retail.xlsx")),usecols=["InvoiceNo","StockCode","Quantity","InvoiceDate","Country"],engine="openpyxl")
    a=a[(a.Country=="United Kingdom") & (a.Quantity>0) & ~a.InvoiceNo.astype(str).str.startswith("C")]
    a=a[a.StockCode.astype(str).str.fullmatch(r"\d{5}[A-Za-z]?")].copy()
    a["week"]=a.InvoiceDate.dt.to_period("W-SUN").dt.start_time
    a["sku"]=a.StockCode.astype(str)
    a=a[a.week.between("2010-12-06","2011-11-28")]
    cutoff=pd.Timestamp("2011-09-05")
    top=a[a.week<cutoff].groupby("sku").size().nlargest(20).index
    weekly=a[a.sku.isin(top)].groupby(["sku","week"]).Quantity.sum()
    idx=pd.MultiIndex.from_product([top,pd.date_range(a.week.min(),a.week.max(),freq="W-MON")],names=["sku","week"])
    return weekly.reindex(idx,fill_value=0).rename("y").reset_index().rename(columns={"sku":"series","week":"t"}),cutoff

def grid():
    name="DE_load_actual_entsoe_transparency"
    d=pd.read_csv(get("grid.csv"),usecols=["utc_timestamp",name])
    d["t"]=pd.to_datetime(d.utc_timestamp,utc=True).dt.tz_convert(None)
    d=d[d.t.between("2018-01-01","2019-12-31 23:00")][["t",name]].rename(columns={name:"y"}).assign(series="Germany")
    if (Path(os.environ.get("PORTFOLIO_DATA","data"))/"weather.json").is_file() or os.environ.get("PORTFOLIO_WEATHER")=="1":
        h=json.loads(get("weather.json").read_text())["hourly"]
        v=pd.DataFrame({"t":pd.to_datetime(h["time"])+pd.Timedelta(days=1),"temp_lag24":h["temperature_2m"]})
        d=d.merge(v,on="t",how="left",validate="one_to_one")
    return d,pd.Timestamp("2019-10-01")

def transit():
    d=pd.read_csv(get("transit.csv"),dtype={"station_complex_id":str})
    d=d.rename(columns={"station_complex_id":"series","riders":"y"})
    d["t"]=pd.to_datetime(d.transit_timestamp)
    return d[["series","t","y"]],pd.Timestamp("2024-10-01")

def cloud():
    d=pd.DataFrame(json.loads(get("wikimedia-response.txt").read_text())["items"])
    d["t"]=pd.to_datetime(d.timestamp,format="%Y%m%d%H")
    return d.rename(columns={"views":"y"})[["t","y"]].assign(series="English Wikipedia"),pd.Timestamp("2026-11-16")

def hotels():
    d=pd.read_csv(get("hotel.csv"),low_memory=False)
    arrive=pd.to_datetime(dict(year=d.arrival_date_year,month=pd.to_datetime(d.arrival_date_month,format="%B").dt.month,day=d.arrival_date_day_of_month))
    d["t"]=arrive-pd.to_timedelta(d.lead_time,unit="D")
    d["outcome_time"]=pd.to_datetime(d.reservation_status_date)
    d["night_bucket"]=d.stays_in_weekend_nights+d.stays_in_week_nights
    d["arrival_weekday"]=arrive.dt.dayofweek
    d["arrival_month"]=arrive.dt.month
    d["y"]=d.is_canceled
    d["series"]=d.hotel
    cutoff=pd.Timestamp("2017-04-01")
    d=d[d.t.ge("2015-07-01") & d.t.le("2017-06-30") & d["night_bucket"].gt(0)].copy()
    return d,cutoff

def shipments():
    with ZipFile(get("olist.zip")) as z:
        o=pd.read_csv(z.open("olist_orders_dataset.csv"))
        customers=pd.read_csv(z.open("olist_customers_dataset.csv"),usecols=["customer_id","customer_state"])
        sellers=pd.read_csv(z.open("olist_sellers_dataset.csv"),usecols=["seller_id","seller_state"])
        items=pd.read_csv(z.open("olist_order_items_dataset.csv"),usecols=["order_id","seller_id","price","freight_value"])
    items=items.merge(sellers,how="left",on="seller_id",validate="many_to_one")
    ag=items.groupby("order_id").agg(items=("seller_id","size"),seller_count=("seller_id","nunique"),seller_state=("seller_state","first"),price=("price","sum"),freight=("freight_value","sum"))
    d=o.merge(customers,on="customer_id",validate="many_to_one").merge(ag,on="order_id",validate="one_to_one")
    d["t"]=pd.to_datetime(d.order_approved_at)
    d["outcome_time"]=pd.to_datetime(d.order_delivered_customer_date)
    promise=pd.to_datetime(d.order_estimated_delivery_date)
    purchased=pd.to_datetime(d.order_purchase_timestamp)
    d=d.assign(promised_days=(promise.dt.normalize()-d.t.dt.normalize()).dt.days,approval_hours=(d.t-purchased).dt.total_seconds()/3600,weekday=d.t.dt.dayofweek,same_state=(d.seller_state==d.customer_state).astype(int),series=d.customer_state,y=(d.outcome_time.dt.normalize()>promise.dt.normalize()).astype(int))
    d=d[d.t.between("2017-01-01","2018-08-20") & d.outcome_time.notna() & d.outcome_time.ge(d.t) & promise.notna() & d.approval_hours.ge(0) & d.promised_days.ge(0) & d.seller_count.eq(1)]
    return d,pd.Timestamp("2018-06-01")
