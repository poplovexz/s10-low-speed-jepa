"""Synthetic fixtures live only in a temporary folder. No robot data produced."""
from tempfile import TemporaryDirectory
from pathlib import Path
import argparse
from gait import read
from v7.match import load,save
from accept.paired import blank,metadata
from accept.evidence import forms,inspect,TRACK


def check(folder,cfg):
    with TemporaryDirectory() as temp:
        root=Path(temp)
        data=root/'test-fixture'
        data.mkdir()
        blank(folder,cfg,data)
        forms(folder,cfg,data)
        _,joints,axes=metadata(folder,cfg)
        mock=data/'unmeasured.txt'
        mock.write_text('Synthetic validator test only')
        def run(name):
            out=root/name
            out.mkdir()
            return inspect(folder,cfg,data,out)
        baseline=run('empty')
        assert not baseline['positive_pairs'] and not baseline['axes_with_temperature']
        template=dict(status='complete',pair_id='synthetic',device='test',firmware='test',surface='test',
              payload='0',window_s='1',battery='test',ambient_c='0',raw_trace=mock.name)
        for name in ['speed','course','temperature']:
            path=data/(name+'.csv')
            entries=load(path)
            for line in entries:
                line.update(template)
                if name=='speed':
                    line.update(dx_m='0',dy_m='0',yaw_rad='0',actual=line['cmd'],external_tracking=mock.name)
                    line[TRACK[line['axis']]]=line['actual']
                elif name=='temperature':
                    line.update(start_c='0',end_c='0',peak_c='0')
                else:
                    line.update(condition='synthetic',completed='yes',smoothness='test',
                                appearance='test',reviewer='test',video=mock.name)
            path.unlink()
            save(path,entries)
        good=run('paired')
        assert good['positive_pairs']==len(axes) and good['axes_with_temperature']==sorted(axes)
        assert good['obstacle_pairs']==good['gait_pairs']==1 and not good['unresolved_rows']
        assert len(load(root/'paired'/'paired.csv'))==len(joints)*len(axes)
        speeds=data/'speed.csv'
        entries=load(speeds)
        entries[0][TRACK[entries[0]['axis']]]='0'
        speeds.unlink()
        save(speeds,entries)
        assert run('missing-motion')['positive_pairs']==len(axes)-1
        mock.unlink()
        try:
            run('missing-trace')
        except ValueError as e:
            assert 'Missing local evidence' in str(e)
        else:
            raise AssertionError('Accepted a missing raw trace')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--folder',type=Path,required=True)
    cli.add_argument('--config',type=Path,required=True)
    a=cli.parse_args()
    check(a.folder,read(a.config))
    print('Temporary fixture passed')
