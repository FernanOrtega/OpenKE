import os
import ast
import json
import re


model = 'TransD'
times = None
with open('times.json', 'r') as f_times:
    s = f_times.read()
    times = ast.literal_eval(s)


if model not in times:
    times[model] = {}

filepath = 'train_kgeroller_datasets.transD.log'
with open(filepath) as fp:
    current_domain = None
    current_site = None
    for line in fp:
        match_dataset = re.match('^Training dataset (\w+) for site ([\w\.]+)$', line)
        match_time = re.match('^Training time: (\d+\.\d+)$', line)
        if match_dataset:
            domain = match_dataset.group(1)
            site = match_dataset.group(2)
            print("Dataset: {}, site: {}".format(domain, site))
            current_domain = domain
            current_site = site
        elif match_time:
            time = match_time.group(1)
            print("Time: {}".format(time))
            if domain not in times.get(model):
                times.get(model)[domain] = {}
            times.get(model).get(domain)[site] = time

json = json.dumps(times)
with open("times.json", "w") as f:
    f.write(json)
