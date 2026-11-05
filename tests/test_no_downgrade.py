import unittest
from flexible_search import replacement_allowed,engineering_check


def allowed(field,old,new):
    return replacement_allowed(field,'old','new',{(field,'old'):old,(field,'new'):new})


class NoDowngradeTests(unittest.TestCase):
    def test_scope_loss(self):
        self.assertFalse(allowed('v082','U[全车]','U[驾驶位]'))
        self.assertFalse(allowed('v064','U[前排]','U[驾驶席]'))
        self.assertTrue(allowed('v082','U[驾驶位]','U[全车]'))

    def test_mirror_position_and_light_are_bound(self):
        self.assertFalse(allowed('v063','U[主驾驶位+有照明,副驾驶位+有照明]','U[主驾驶位+无照明]'))
        self.assertFalse(allowed('v063','U[主驾驶位+有照明,副驾驶位+无照明]','U[主驾驶位+无照明,副驾驶位+有照明]'))
        self.assertTrue(allowed('v063','U[主驾驶位+无照明,副驾驶位+无照明]','U[主驾驶位+有照明,副驾驶位+有照明]'))

    def test_new_feature_cannot_offset_removed_feature(self):
        self.assertFalse(allowed('v040','U[CarPlay,Carlink,HUAWEI HiCar]','U[Carlink,HUAWEI HiCar,荣耀车联]'))
        self.assertFalse(allowed('v060','U[加热,电动折叠]','U[电动折叠,记忆]'))
        self.assertTrue(allowed('v060','U[加热,电动折叠]','U[加热,电动折叠,记忆]'))

    def test_counts_and_intervals(self):
        self.assertFalse(allowed('v030','U[前排3个]','U[前排1个,后排2个]'))
        self.assertTrue(allowed('v030','U[前排3个]','U[前排3个,后排2个]'))
        self.assertFalse(allowed('v032','U[9–12]','U[5–8]'))
        self.assertFalse(allowed('v032','U[5–8]','U[17–20,5–8]'))
        self.assertTrue(allowed('v032','U[5–8]','U[9–12]'))
        self.assertFalse(allowed('v037','U[(12.3,15]]','U[(10,12.3]]'))

    def test_explicit_grades(self):
        for f,a,b in [('v034','5G','4G'),('v069','三区','双区'),('v070','自动','手动'),('v093','胎压显示','胎压报警'),('v096','全尺寸','仅补胎工具'),('v056','LED','卤素')]:
            with self.subTest(field=f):self.assertFalse(allowed(f,f'U[{a}]',f'U[{b}]'))
        self.assertTrue(allowed('v093','U[胎压报警]','U[胎压显示]'))
        self.assertFalse(allowed('v056','U[LED]','U[LED,卤素]'))

    def test_unordered_replacements_and_aliases(self):
        self.assertTrue(allowed('v033','U[BOSE]','U[丹拿]'))
        self.assertTrue(allowed('v094','U[265/45 R21]','U[245/45 R19]'))
        self.assertTrue(allowed('v024','U[真皮]','U[织物]'))
        self.assertFalse(allowed('v090','U[前排]','U[前排侧气囊]'))
        self.assertFalse(allowed('v082','U[主驾驶位]','U[驾驶席]'))

    def test_supply(self):
        self.assertFalse(allowed('v001','标配','选装'))
        self.assertFalse(allowed('v060','S[加热];O[记忆]','O[加热];S[记忆]'))
        self.assertTrue(allowed('v001','选装','标配'))

    def test_common_engineering_gate(self):
        vals={('v082','a'):'U[全车]',('v082','b'):'U[驾驶位]'}
        self.assertEqual(engineering_check({'v082':'a'},{'v082':'b'},{},vals)['status'],'rejected')

    def test_mixed_supply_preserves_standard_capability(self):
        self.assertFalse(allowed('v054','S[多色]','S[单色];O[30色 (6000元)]'))
        self.assertTrue(allowed('v060','S[加热];O[记忆]','S[加热,记忆]'))
        self.assertTrue(allowed('v030','S[前排2个];O[后排2个]','S[前排2个,后排2个]'))
        self.assertTrue(allowed('v009','O[真皮]','S[真皮]'))
        self.assertTrue(allowed('v056','O[LED]','S[LED]'))
        self.assertTrue(allowed('v054','S[单色];O[30色]','S[30色]'))
        self.assertFalse(allowed('v060','O[记忆];U[加热]','O[记忆];S[加热]'))

    def test_dictionary_synonyms_and_coarse_app(self):
        from no_downgrade import evaluate_change
        self.assertTrue(allowed('v060','S[电动调节 图示]','S[电动调节,加热]'))
        self.assertTrue(allowed('v060','S[外后视镜电动调节]','S[电动调节,加热]'))
        self.assertEqual(evaluate_change('v044','S[远程控制]','S[空调控制,车辆启动,车门控制]')['status'],'needs_review')

    def test_app_review_reaches_rank_risks(self):
        from types import SimpleNamespace
        from evidence_feature_search import EvidenceFeatureSearch
        values={('v044','a'):'S[远程控制]',('v044','b'):'S[空调控制,车辆启动,车门控制]'}
        fake=SimpleNamespace(original={'v044':'a'},names={'v044':'APP远程控制'},
            service=SimpleNamespace(values=values),model=SimpleNamespace(cap=SimpleNamespace(content_by_code=values)))
        flags,notes=EvidenceFeatureSearch.risks(fake,{'v044':'b'})
        self.assertIn('capability_scope_review',flags)
        self.assertTrue(any('原功能范围需核验' in n for n in notes))


if __name__=='__main__':unittest.main()
