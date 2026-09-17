#!/bin/bash
#PBS -l walltime=240:00:00 
#PBS -l nodes=1:ppn=48:AMD.FX6274   
#PBS -d /home/ppxasjsm/NO_BACKUP/PolyAlanine/Amber03/prodcution
#PBS -o Amber03_0
#PBS -e Amber03_0
#PBS -j oe
#PBS -N PolyAlanine
date
hostname

mdrun -nt 48 -s md_production0 -deffnm run0/md_production0  -dlb yes

