import requests
import pandas as pd

API_KEY = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJpdmFub3ZhYXZhbmVzYTJAZ21haWwuY29tIiwianRpIjoiZjAwYmZlZWItZjg1Ni00NWQxLWI3Y2EtNGViMDZkMjlhYWUyIiwiZXhwIjoxNzk4NjI4NjAxLCJpc3MiOiJBRU1FVCIsImlhdCI6MTc4OTk4ODYwMSwidXNlcklkIjoiZjAwYmZlZWItZjg1Ni00NWQxLWI3Y2EtNGViMDZkMjlhYWUyIiwicm9sZSI6IiJ9.jfIhVWK5Mnn3Tu8JUCVXWahk_9Ap8nlx8raqm4kZIyE"


urls = [
    "https://opendata.aemet.es/opendata/api/valores/climatologicos/inventarioestaciones/todasestaciones/",
    "https://opendata.aemet.es/opendata/api"
]

for url in urls:

    print("\n" + "=" * 80)
    print(url)
    print("=" * 80)

    try:

        r = requests.get(
            url,
            params={"api_key": API_KEY}
        )

        print("STATUS:", r.status_code)

        try:
            print(r.json())
        except:
            print(r.text[:2000])

    except Exception as e:
        print(e)