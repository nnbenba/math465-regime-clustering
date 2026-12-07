"""Assets, periods, splits and events. Equity-style assets use the paper's S&P 500 period and splits."""
PAPER = dict(
    start="2007-01-01", end="2020-12-31",
    folds=[("2010-12-31", "2012-12-31"), ("2014-12-31", "2017-12-31")], val_end="2017-12-31",
    flag_event=("COVID", "2020-02-20"),
)
COMMON_EVENTS = {"GFC": ("2008-09-15", "2009-03-31"), "Aug 2011": ("2011-08-01", "2011-10-31"),
                 "COVID": ("2020-03-01", "2020-04-30")}


def paper_asset(name, ticker, group, extra=None):
    return dict(name=name, ticker=ticker, group=group, csv=f"data/{ticker.replace('^', '').replace('=', '_')}.csv",
                events={**COMMON_EVENTS, **(extra or {})}, **PAPER)


ASSETS = [
    paper_asset("S&P 500", "^GSPC", "Reference"),
    paper_asset("Gold (GLD)", "GLD", "Commodities", {"2013 gold crash": ("2013-04-12", "2013-06-28")}),
    paper_asset("Crude oil (USO)", "USO", "Commodities", {"2014-16 oil crash": ("2014-11-27", "2016-02-11")}),
    paper_asset("Copper futures (HG=F)", "HG=F", "Commodities", {"2015 China slowdown": ("2015-07-01", "2016-01-31")}),
    paper_asset("Broad commodities (DBC)", "DBC", "Commodities", {"2014-16 oil crash": ("2014-11-27", "2016-02-11")}),
    paper_asset("Nasdaq-100 (QQQ)", "QQQ", "Tech", {"Q4 2018": ("2018-10-10", "2018-12-31")}),
    paper_asset("US tech sector (XLK)", "XLK", "Tech", {"Q4 2018": ("2018-10-10", "2018-12-31")}),
    paper_asset("US financials (XLF)", "XLF", "Other", {"Q4 2018": ("2018-10-10", "2018-12-31")}),
    paper_asset("Long Treasuries (TLT)", "TLT", "Other", {"2013 taper tantrum": ("2013-05-22", "2013-09-30")}),
    paper_asset("Developed ex-US equities (EFA)", "EFA", "Other", {"2011-12 euro crisis": ("2011-07-01", "2011-12-31")}),
    dict(name="Bitcoin (BTC-USD)", ticker="BTC-USD", group="Other", csv="data/BTC-USD.csv",
         start="2015-01-01", end="2024-12-31",
         folds=[("2018-12-31", "2020-12-31"), ("2020-12-31", "2022-12-31")], val_end="2022-12-31",
         flag_event=None,
         events={"2018 crash": ("2018-01-15", "2018-02-28"), "COVID": ("2020-03-01", "2020-04-30"),
                 "May-Jun 2022 (Terra/3AC)": ("2022-05-05", "2022-06-30"), "Nov 2022 (FTX)": ("2022-11-07", "2022-11-30")}),
]
