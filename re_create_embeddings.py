import os
from train_kgeroller_datasets import get_idx2clazz, get_idx2entity
import ast
import json


def split_embeddings(embedding: {}, target_path: str, idx2entity: {}, idx2clazz: {}) -> None:
    a_reg_entity_embeddings = embedding.get('ent_embeddings') if 'ent_embeddings' in embedding else None
    a_re_entity_embeddings = embedding.get('ent_re_embeddings') if 'ent_re_embeddings' in embedding else None
    a_im_entity_embeddings = embedding.get('ent_im_embeddings') if 'ent_im_embeddings' in embedding else None
    os.makedirs(target_path, exist_ok=True)
    training_csv_path = os.path.join(target_path, 'training.csv')
    testing_csv_path = os.path.join(target_path, 'testing.csv')
    if a_reg_entity_embeddings is not None:
        dimension = len(a_reg_entity_embeddings[0])
        num_rows = len(a_reg_entity_embeddings)
    elif a_re_entity_embeddings is not None and a_im_entity_embeddings is not None:
        dimension = len(a_re_entity_embeddings[0])
        num_rows = len(a_re_entity_embeddings)
    else:
        raise ValueError('There is no embeddings :(')

    with open(training_csv_path, 'w') as training_embeddings:
        with open(testing_csv_path, 'w') as testing_embeddings:
            reg_embeddings_header = ['f' + str(position).zfill(3) for position in range(dimension)
                                     if a_reg_entity_embeddings is not None]
            re_embeddings_header = ['f' + str(position).zfill(3) + '.re' for position in range(dimension)
                                    if a_re_entity_embeddings is not None]
            im_embeddings_header = ['f' + str(position).zfill(3) + '.im' for position in range(dimension)
                                    if a_im_entity_embeddings is not None]
            header = ','.join(
                ['node', 'clazz'] + reg_embeddings_header + re_embeddings_header + im_embeddings_header) + '\n'
            training_embeddings.write(header)
            testing_embeddings.write(header)

            for idx in range(num_rows):
                entity = idx2entity.get(str(idx))
                clazz_vector = idx2clazz.get(str(idx))
                clazz = clazz_vector[1]
                is_training = clazz_vector[0]

                row_embeddings = []
                if a_reg_entity_embeddings is not None:
                    row_embeddings += [str(x) for x in a_reg_entity_embeddings[idx]]

                if a_re_entity_embeddings is not None and a_im_entity_embeddings is not None:
                    row_embeddings += [str(x) for x in a_re_entity_embeddings[idx]] + \
                                      [str(x) for x in a_im_entity_embeddings[idx]]

                line = ','.join([entity] + [clazz] + row_embeddings) + '\n'
                if is_training == 'true':
                    training_embeddings.write(line)
                elif is_training == 'false':
                    testing_embeddings.write(line)
                else:  # For null cases, we ignore them.
                    pass


def read_embeddings_from_file(json_file_path: str):
    with open(json_file_path, 'r') as f_embs:
        json_result = json.load(f_embs)
        return json_result


# embeddings = read_embeddings_from_file('./KGEModel/ComplEx/RealEstate/www.trulia.com/embedding.vec.json')
# print('Raw embeddings loaded!')
# split_embeddings(embeddings, './KGEEmbeddings/ComplEx/RealEstate/www.trulia.com/',
#                  get_idx2entity('./KGEAquilaDatasets/RealEstate', 'www.trulia.com'),
#                  get_idx2clazz('./KGEAquilaDatasets/RealEstate', 'www.trulia.com'))

datasets_path = './KGEAquilaDatasets'
raw_embeddings_path = './KGEModel'
model_path = './KGEModel'
out_path = './KGEEmbeddings'

model = 'ComplEx'

raw_embeddings_path = os.path.join(raw_embeddings_path, model)

for domain in os.listdir(raw_embeddings_path):
    domain_raw_embeddings_path = os.path.join(raw_embeddings_path, domain)
    dataset_domain_path = os.path.join(datasets_path, domain)
    for site in os.listdir(domain_raw_embeddings_path):
        print('Recreating embeddings for dataset {} and site {}.'.format(domain, site))
        embeddings = read_embeddings_from_file(os.path.join(domain_raw_embeddings_path, site, 'embedding.vec.json'))
        print('Raw embeddings loaded!')
        split_embeddings(embeddings, os.path.join(out_path, model, domain, site),
                         get_idx2entity(dataset_domain_path, site),
                         get_idx2clazz(dataset_domain_path, site))
