"""Prompt sets shared by the benchmarks. A random-looking tag is put in front of every prompt so no two requests are the same."""
import hashlib

CODE = ["Write a Python class for a bank account with deposits, withdrawals and a history.",
        "Write a JavaScript function that groups a list of orders by customer, with comments.",
        "Write a bash script that backs up a folder and keeps the newest seven copies.",
        "Write a Python function that parses a CSV file without using the csv module.",
        "Write a Go program that counts word frequencies in a text file and prints the top ten.",
        "Write a SQL schema and five example queries for a small library.",
        "Write a C function that reverses a singly linked list, with a small test program.",
        "Write a Python script that renames photos by the date in their file name."]
PROSE = ["Explain how photosynthesis works to a curious teenager.", "Write a short story about a lighthouse keeper who finds a letter.",
         "Describe the causes of the First World War.", "Compare solar and wind power for a small town.",
         "Explain how a bill becomes a law in Australia.", "Write a travel guide for a weekend in Hobart.",
         "Explain why the sky is blue and sunsets are red.", "Write a letter to a friend about learning to bake bread."]
STRUCT = ["Return a JSON array of 25 fictional employees with id, name, email, department, start_date and salary. Output only JSON.",
          "Make a markdown table of the planets of the solar system with diameter, mass, day length, year length and number of moons.",
          "Return a JSON object describing a fictional online shop: name, address, 8 products (sku, name, price, stock, tags) and opening hours for each weekday. Output only JSON.",
          "Write a YAML file for a docker compose stack with a web server, an API, a database, a cache and a worker, with health checks.",
          "Make a markdown table comparing ten programming languages by year, typing, main use, package manager and one strength.",
          "Return 30 lines of CSV with a header: date, city, temperature_c, humidity, wind_kmh. Output only CSV."]
CHAT = [[("What's a good first houseplant?", "A pothos. It copes with low light and missed waterings."), "How often should I water it, and how do I know when?"],
        [("I'm flying to Japan for ten days in April.", "Lovely timing: cherry blossom season in much of the country."), "Could you plan the first four days for me, with trains?"],
        [("My laptop has become slow.", "How old is it, and does it feel slow all the time or only with some programs?"), "Four years old, and mostly when the browser is open. What should I try?"],
        [("I want to start running.", "Great! Start with a mix of walking and running, three days a week."), "Can you give me an eight week plan up to 5 km?"],
        [("Can you explain inflation simply?", "Prices rise over time, so the same money buys less."), "Why do central banks raise interest rates to fight it?"],
        [("I have chicken, rice and broccoli.", "You could make a quick stir-fry."), "Give me the recipe for two people, with times."]]


def ref(*k):
    return "[ref " + hashlib.sha256(repr(k).encode()).hexdigest()[:8] + "] "
