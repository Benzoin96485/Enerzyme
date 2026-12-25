import argparse
import sys

from ._execution import deterministic_argument, execution


def get_parser():
    parser = argparse.ArgumentParser(
        prog="enerzyme",
        description="Train, inspect and run interatomic potentials.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(title="Valid subcommands", dest="command")
    from .certification.cli import add_arguments
    from .diagnostics.assessment import add_arguments as add_assessment
    from .diagnostics.ase_benchmark import add_arguments as add_ase_benchmarks
    from .diagnostics.audit import add_arguments as add_audits
    from .diagnostics.benchmark import add_arguments as add_benchmarks
    from .diagnostics.examples import add_arguments as add_examples
    from .diagnostics.pretrained import add_arguments as add_pretrained

    add_arguments(subparsers)
    add_audits(subparsers)
    add_assessment(subparsers)
    add_benchmarks(subparsers)
    add_ase_benchmarks(subparsers)
    add_examples(subparsers)
    add_pretrained(subparsers)
    subparsers.add_parser("recipe", help="inspect a recipe, its rewrites and source contracts")
    subparsers.add_parser("calibrate", help="measure and validate layer fusions on a workload")
    subparsers.add_parser("diagnose", help="diagnose conditioning and individual compiler rewrites")
    terachem = subparsers.add_parser("collect-terachem", help="convert existing TeraChem labels into a pickle")
    terachem.add_argument("manifest", help="JSON list of file groups relative to this manifest")
    terachem.add_argument("--output", required=True, help="new Datahub pickle file")
    terachem.add_argument("--charge", type=int, help="total charge of each structure")

    parser_train = subparsers.add_parser(
        "train",
        help="train a machine learning force field",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_train.add_argument('-c', '--config_path', type=str, 
        help='training config'
    )
    parser_train.add_argument('-o', '--output_dir', type=str, default='../results',
                    help='the output directory for saving artifact')

    parser_predict = subparsers.add_parser(
        "predict",
        help="predict properties of molecules with machine learning force fields",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_predict.add_argument('-m', '--model_dir', type=str,
                    help='the directory of models')
    parser_predict.add_argument('-o', '--output_dir', type=str, default='../results',
                help='the output directory for saving artifact')    
    parser_predict.add_argument('-c', '--config_path', type=str, 
        help='prediction config'
    )
    parser_predict.add_argument('-s', '--simple_predict', action='store_true', default=False,
        help='simple prediction'
    )
    parser_predict.add_argument('-mc', '--model_config_path', type=str, default=None,
        help='the model configuration file'
    )
    parser_predict.add_argument("--precision-policy",
        help="apply an enerzyme precision --test-mode report to one active potential, one graph at a time")
    deterministic_argument(parser_predict)

    parser_simulate = subparsers.add_parser(
        "simulate",
        help="simulate molecules with machine learning force fields",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_simulate.add_argument('-c', '--config_path', type=str, required=True, 
        help='simulation config'
    )
    parser_simulate.add_argument('-m', '--model_dir', type=str,
                    help='the directory of models', default=".")
    parser_simulate.add_argument('-o', '--output_dir', type=str, default='.',
        help='the output directory for saving artifacts')
    parser_simulate.add_argument('-cp', '--calculator_patch', type=str, default=None,
        help='the external calculator patch path')
    parser_simulate.add_argument('-pp', '--plumed_patch', type=str, default=None,
        help='the external plumed patch path')
    parser_simulate.add_argument('-mc', '--model_config_path', type=str, default=None,
        help='the model configuration file'
    )
    
    parser_extract = subparsers.add_parser(
        "extract",
        help="extract substructures from molecules with machine learning force fields",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_extract.add_argument('-c', '--config_path', type=str, default='', 
        help='extraction config'
    )
    parser_extract.add_argument('-m', '--model_dir', type=str,
                    help='the directory of models')
    parser_extract.add_argument('-o', '--output_dir', type=str, default='../results',
        help='the output directory for saving artifact')
    parser_extract.add_argument('-s', '--skip_prediction', default=False, action='store_true')
    parser_extract.add_argument('-mc', '--model_config_path', type=str, default=None,
        help='the model configuration file'
    )

    parser_collect = subparsers.add_parser(
        "collect",
        help="Process and save preloaded data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_collect.add_argument('-c', '--config_path', type=str, default='', 
        help='data process config'
    )
    parser_collect.add_argument('-o', '--output_dir', type=str, default='../results',
        help='the output directory for saving artifact')

    parser_annotate = subparsers.add_parser(
        "annotate",
        help="Drive QM calculations",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_annotate.add_argument('-c', '--config_path', type=str, default='', 
        help='QM annotate config'
    )
    parser_annotate.add_argument('-t', '--tmp_dir', type=str, default='.', 
        help='QM annotate tmp directory'
    )
    parser_annotate.add_argument('-o', '--output_dir', type=str, default='.', 
        help='QM annotate output directory'
    )
    parser_annotate.add_argument('-s', '--start', type=int, default=0, 
        help='QM annotate start index'
    )
    parser_annotate.add_argument('-e', '--end', type=int, default=-1, 
        help='QM annotate end index'
    )

    parser_bond = subparsers.add_parser(
        "bond",
        help="Give bonds to molecules",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_bond.add_argument('-p', '--pdb_path', type=str, required=True, 
        help='input pdb file path'
    )
    parser_bond.add_argument('-m', '--mol_path', type=str, required=True, 
        help='output mol file path'
    )
    parser_bond.add_argument('-i', '--img_path', type=str, required=False, 
        help='output img file path'
    )
    parser_bond.add_argument('-t', '--template_path', type=str, required=False, 
        help='template sdf file path'
    )

    parser_listen = subparsers.add_parser(
        "listen",
        help="Listen to requests",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_listen.add_argument('-c', '--config_path', type=str, default='', 
        help='listen config'
    )
    parser_listen.add_argument('-m', '--model_dir', type=str, default=None,
                    help='the directory of models (optional in external-calculator shell mode)')
    parser_listen.add_argument('-o', '--out_dir', type=str, default='../results',
        help='the output directory for saving artifact')
    parser_listen.add_argument('-b', '--bind', type=str, default='0.0.0.0:5000',
        help='the address to bind to')
    parser_listen.add_argument('-mc', '--model_config_path', type=str, default=None,
        help='the model configuration file'
    )
    parser_listen.add_argument('-cp', '--calculator_patch', type=str, default=None,
        help='the external calculator patch path'
    )

    parser_request = subparsers.add_parser(
        "request",
        help="Request a calculation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_request.add_argument('-u', '--url', type=str, default='0.0.0.0:5000', 
        help='the url of the server')
    parser_request.add_argument('-f', '--format', type=str, default='ORCA',
        help='the format of the input file')
    parser_request.add_argument('-i', '--input_file', type=str, default='',
        help='the input file')
    parser_request.add_argument('-k', '--model_key', type=str, default='',
        help='the key of the model')

    parser_kill = subparsers.add_parser(
        "kill",
        help="Send shutdown signal to listening server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_kill.add_argument('-u', '--url', type=str, default='0.0.0.0:5000', 
        help='the url of the server to shutdown')

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
    return args


def train(args):
    from .train import FFTrain
    moltrain = FFTrain(
        out_dir=args.output_dir,
        config_path=args.config_path
    )
    moltrain.train_all()


def predict(args):
    from .predict import FFPredict
    molpredict = FFPredict(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        config_path=args.config_path,
        model_config_path=args.model_config_path,
        simple_predict=args.simple_predict,
        precision_policy=args.precision_policy,
    )
    molpredict.predict()


def simulate(args):
    from .simulate import FFSimulate
    molsimulate = FFSimulate(
        model_dir=args.model_dir,
        config_path=args.config_path,
        out_dir=args.output_dir,
        calculator_patch=args.calculator_patch,
        plumed_patch=args.plumed_patch,
        model_config_path=args.model_config_path
    )
    molsimulate.run()


def extract(args):
    from .predict import FFPredict
    from .extract import FFExtract
    molpredict = FFPredict(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        config_path=args.config_path,
        model_config_path=args.model_config_path
    )
    molextract = FFExtract(
        predictor=molpredict,
        model_dir=args.model_dir,
        config_path=args.config_path,
        output_dir=args.output_dir,
        skip_prediction=args.skip_prediction
    )
    molextract.extract()


def collect(args):
    from .collect import FFCollect
    FFCollect(
        out_dir=args.output_dir,
        config_path=args.config_path
    )


def annotate(args):
    from .annotate import QMAnnotate
    molannotate = QMAnnotate(
        config_path=args.config_path,
        tmp_dir=args.tmp_dir,
        out_dir=args.output_dir,
        start=args.start,
        end=args.end
    )
    molannotate.drive()


def bond(args):
    from .bond import pdb2mol
    pdb2mol(args.pdb_path, args.mol_path, args.img_path, args.template_path)


def listen(args):
    from .listen import FFListen
    FFListen(
        config_path=args.config_path, 
        model_dir=args.model_dir, 
        out_dir=args.out_dir,
        bind=args.bind,
        model_config_path=args.model_config_path,
        calculator_patch=args.calculator_patch,
    ).listen()


def request(args):
    from .request import FFRequest
    FFRequest(
        url=args.url,
        format=args.format,
        input_file=args.input_file,
        model_key=args.model_key
    )


def kill(args):
    import requests

    try:
        # Send shutdown request to the server
        response = requests.post(f'http://{args.url}/shutdown', timeout=5)
        if response.status_code == 200:
            print(f"Shutdown signal sent successfully to {args.url}")
        else:
            print(f"Failed to send shutdown signal. Status code: {response.status_code}")
    except requests.exceptions.ConnectionError:
        print(f"Could not connect to server at {args.url}. Server may already be stopped.")
    except requests.exceptions.Timeout:
        print(f"Request to {args.url} timed out.")
    except Exception as e:
        print(f"Error sending shutdown signal: {e}")


def main():
    if sys.argv[1:2] == ["recipe"]:
        from .models.mp.recipe.__main__ import main as inspect_recipe
        return inspect_recipe(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] in ("calibrate", "diagnose"):
        import yaml
        try:
            if sys.argv[1] == "calibrate":
                from .diagnostics.calibration import main as run_check
            else:
                from .diagnostics.numerics import main as run_check
            return run_check(sys.argv[2:]) or 0
        except (ValueError, OSError, TypeError, KeyError, RuntimeError, ImportError, yaml.YAMLError) as exc:
            argparse.ArgumentParser(prog=f"enerzyme {sys.argv[1]}").error(str(exc))
    args = get_parser()
    with execution(getattr(args, "deterministic", False)):
        return _dispatch(args)


def _dispatch(args):
    if args.command is None:
        return 0
    if args.command == "collect-terachem":
        from .data.terachem import convert_manifest
        try:
            rows = convert_manifest(args.manifest, args.output, args.charge)
        except (ValueError, OSError, TypeError, KeyError) as exc:
            argparse.ArgumentParser(prog="enerzyme collect-terachem").error(str(exc))
        print(f"Wrote {len(rows)} structures to {args.output}")
        return 0
    if args.command == "assess":
        from .diagnostics.assessment import run
        return run(args)
    if args.command == "audit":
        from .diagnostics.audit import run
        return run(args)
    if args.command == "benchmark":
        from .diagnostics.benchmark import run
        return run(args)
    if args.command == "benchmark-ase":
        from .diagnostics.ase_benchmark import run
        return run(args)
    if args.command == "examples":
        from .diagnostics.examples import run
        return run(args)
    if args.command == "pretrained":
        from .diagnostics.pretrained import run
        return run(args)
    if args.command in ('certify', 'precision'):
        from .certification.cli import run
        return run(args)
    from .utils.base_logger import logger

    if args.command == 'train':
        train(args)
    elif args.command == 'predict':
        try:
            predict(args)
        except (ValueError, OSError, RuntimeError) as error:
            if not args.precision_policy:
                raise
            argparse.ArgumentParser(prog="enerzyme predict").error(str(error))
    elif args.command == 'simulate':
        simulate(args)
    elif args.command == 'collect':
        collect(args)
    elif args.command == 'extract':
        extract(args)
    elif args.command == 'annotate':
        annotate(args)
    elif args.command == 'bond':
        logger.disabled = True
        bond(args)
    elif args.command == 'listen':
        listen(args)
    elif args.command == 'request':
        logger.disabled = True
        request(args)
    elif args.command == 'kill':
        logger.disabled = True
        kill(args)
    else:
        raise NotImplementedError(f"Command {args.command} is not supported now.")
    logger.info("job complete")


if __name__ == '__main__':
    sys.exit(main())
