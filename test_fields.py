import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
import unittest
from PIL import Image
from fields import extract_fields, parse_date, money


class FieldsTest(unittest.TestCase):
    def test_dates_amounts(self):
        self.assertEqual(parse_date("19 MAR 2018"),"2018-03-19")
        self.assertEqual(parse_date("2018-07-31"),"2018-07-31")
        self.assertIsNone(parse_date("31/02/2018"))
        self.assertEqual(money("1,234.56"),"1234.56")
        self.assertEqual(money("123,45"),"123.45")

    def test_total_and_header(self):
        def line(text,y,x=0):
            return dict(text=text,words=[dict(text=text,box=[x,y,x+180,y+20])])
        lines=[line("ATLAS MARKET",10),line("INVOICE NO",90),
               line("DATE 02/03/2026",120),line("SUBTOTAL 90.00",240),
               line("TOTAL TTC",270),line("100.00",270,220),line("CASH 150.00",300)]
        result=extract_fields([lines])
        self.assertEqual([result[k]["value"] for k in result],
                         ["ATLAS MARKET","2026-03-02","100.00"])
        self.assertTrue(all(v["value"] is None for v in extract_fields([[]]).values()))


if __name__ == "__main__":
    unittest.main()
