#!/usr/bin/env python3
"""Prepare a relocatable simulation world, check the selected stations, then start ROS."""
import argparse, os, sys, tempfile, yaml, subprocess
from pathlib import Path
from xml.etree import ElementTree as ET
from ament_index_python.packages import get_package_share_directory as share

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stations',type=int,choices=range(1,15),default=3)
    ap.add_argument('--station-check',action='store_true',help='Use the first view per plant to check station transitions')
    ap.add_argument('--checked-return',action='store_true',help='Allow collision-checked RRTConnect return if staged folding fails')
    ap.add_argument('--moving',action='store_true')
    ap.add_argument('--headless',action='store_true')
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    project=Path(__file__).resolve().parent
    for pkg in ['vision','patrol','ur5e_gripper_moveit_config','ur5e_gripper_control','laser_beam_plugin','realsense_gazebo_plugin']:
        if not Path(share(pkg)).resolve().is_relative_to(project):
            sys.exit('Wrong overlay for '+pkg)
    g=Path(share('ur5e_gripper_moveit_config'))/'gazebo'
    cfg=yaml.safe_load((project/'src/patrol/config/patrol_config.yaml').read_text())
    if args.checked_return:
        cfg['inspection']['ready_return_rrt_enabled']=True
        os.environ['VISUAL_SERVOING_READY_RETURN']='1'
    if args.station_check:
        cfg['aim']['retry_after_new_view_enabled']=True
        cfg['inspection']['diagnostic_view_limit']=1
    row=cfg['rows'][0]
    ids=row['plant_ids'][:args.stations]
    if len(ids)!=args.stations or len(set(ids))!=len(ids) or not set(ids)<={x['id'] for x in cfg['plants']}:
        sys.exit('Invalid station list')
    cfg['rows']=[dict(row,plant_ids=ids)]
    print('Row:',row['id'],'Plants:',ids,flush=True)
    run=Path(tempfile.mkdtemp(prefix='greenhouse-',dir=project/'runs'))
    (run/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    for src in [g/'sim_env.world',g/'leaf_attach_poses.yaml',*(g/'models/pest_template').glob('*.sdf')]:
        dst=run/src.relative_to(g)
        dst.parent.mkdir(exist_ok=True,parents=True)
        text=src.read_text().replace('@SIM_GAZEBO@',str(g))
        dst.write_text(text)
        if dst.suffix=='.world':
            nodes=ET.parse(dst)
            from demo_scene import place
            place(nodes,g/"meshes/plant/plant.obj")
            nodes.find("./world/physics/max_step_size").text="0.0005"
            nodes.find("./world/physics/real_time_update_rate").text="2000"
            nodes.write(dst,encoding="utf-8",xml_declaration=True)
            pests=[m for m in nodes.findall('.//model') if m.get('name','').startswith('pest')]
            if len(pests)!=84:sys.exit('Expected 84 simulated pest models')
            for uri in nodes.findall('.//uri'):
                if uri.text.startswith('file:///') and not Path(uri.text[7:]).exists():
                    sys.exit('Missing mesh '+uri.text)
    os.environ.update(GREENHOUSE_CONFIG=str(run/'config.yaml'),GREENHOUSE_MODELS=str(run),
                      GREENHOUSE_WORLD=str(run/'sim_env.world'),GREENHOUSE_GUI=str(not args.headless).lower(),
                      GREENHOUSE_MOVING=str(int(args.moving)),ROS_LOG_DIR=str(run/'logs'),
                      GAZEBO_RESOURCE_PATH=str(g)+':'+os.environ.get('GAZEBO_RESOURCE_PATH',''))
    print('Run directory:',run,flush=True)
    command=['ros2','launch','patrol','patrol_bringup.launch.py','gazebo_params_file:='+str(project/'clock.yaml')]
    if args.check:
        import numpy as np
        from ultralytics import YOLO
        from vision import obj_detect,det_tf,laser_kill_node,caterpillar_move_node,point_cloud_processor
        from patrol import patrol_node
        model=YOLO(str(Path(obj_detect.__file__).parent/'yolov11/models/best.pt'))
        print(model.task,model.names)
        model.predict(np.zeros((480,640,3),np.uint8),device='cpu',imgsz=800,verbose=False)
        subprocess.run(['xacro',str(g.parent/'urdf/ur5e_gripper.urdf.xacro')],stdout=subprocess.DEVNULL,check=True)
        subprocess.run(command+['--show-args'],check=True)
        print('Preflight passed. No simulated motion was started.')
    else:
        os.execvp(command[0],command)
if __name__=='__main__':
    main()

