"""Save how rich each country was, per person, every year. From the World Bank (CC BY 4.0)."""
import csv
import json
from urllib.request import urlopen

URL = "https://api.worldbank.org/v2/country/CAN;FIN;ITA;KEN;NOR;SGP/indicator/NY.GDP.PCAP.CD?date=2010:2019&format=json&per_page=100"

rows = json.load(urlopen(URL))[1]
with open("data/gdp.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["country", "year", "gdp"])
    for row in sorted(rows, key=lambda r: (r["country"]["value"], r["date"])):
        writer.writerow([row["country"]["value"], row["date"], round(row["value"])])
