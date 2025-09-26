
import json
import numpy as np
import os
class Encoder:
    def __init__(self, path):
        self.path = path
        self.data = self.load_instance(path)
        self.nb_aquacuture = len(self.data[0]['aqua_loc'])
        self.nb_marine = len(self.data[0]['marine_loc'])
        self.nb_auction = len(self.data[0]['auc_loc'])
        self.nb_processing = len(self.data[0]['proc_loc'])
        self.nb_canning = len(self.data[0]['can_loc'])
        self.nb_fresh = len(self.data[0]['fresh_cus_loc'])
        self.nb_processing_customers = len(self.data[0]['proc_cus_loc'])
        self.nb_canning_customers = len(self.data[0]['can_cus_loc'])
        self.nb_waste_customers = len(self.data[0]['waste_loc'])
        self.nb_agrifood_customers = len(self.data[0]['agri_cus_loc'])
        self.nb_pet_customers = len(self.data[0]['pet_cus_loc'])
        self.nb_pharmaceutical_customers = len(self.data[0]['phar_cus_loc'])
        

    def load_instance(self, path):
        with open(path, 'r', encoding="utf-8") as f:
            data = json.load(f)
        return data

    def encode(self):
        # your decoding logic here
        #np.random.seed(45)
        return np.round(np.random.rand(self.nb_aquacuture + self.nb_marine + 2*self.nb_auction + 3*self.nb_processing + 3*self.nb_canning + self.nb_fresh + self.nb_processing_customers + self.nb_canning_customers + 2*self.nb_waste_customers + self.nb_agrifood_customers + self.nb_pet_customers + self.nb_pharmaceutical_customers), 6)


if __name__ == "__main__":
    instance_path = os.path.join("data", "SFLP", "SFLP_5_5_3_2_2_2_2_2_2_2_2_2_s42_france_hautsdefrance.json")
    encoder = Encoder(instance_path)
    encoder_data = encoder.encode()
    print(encoder_data)