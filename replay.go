package main

import (
	"fmt"
	"os"

	"github.com/spf13/cobra"

	"github.com/desenyon/modelrouter/internal/config"
	"github.com/desenyon/modelrouter/internal/embed"
	"github.com/desenyon/modelrouter/internal/eval"
	"github.com/desenyon/modelrouter/internal/optimize"
	"github.com/desenyon/modelrouter/internal/outcome"
	"github.com/desenyon/modelrouter/internal/predict"
)

func replayCommand(load func() (config.Config, error), jsonOut *bool) *cobra.Command {
	var train, test, mode string
	var requireGain bool
	cmd := &cobra.Command{
		Use:   "replay --train train.jsonl --test test.jsonl",
		Short: "Measure decisions against held-out scores and costs without generation calls",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			cfg, err := load()
			if err != nil {
				return err
			}
			if train == "" {
				train = cfg.Router.OutcomesPath
			}
			if train == "" || test == "" {
				return fmt.Errorf("provide --train (or router.outcomes_path) and --test")
			}
			modes := []optimize.Mode{optimize.ModeCost, optimize.ModeBalance, optimize.ModeQuality, optimize.ModeFast}
			if mode != "all" {
				m, ok := optimize.ParseMode(mode)
				if !ok {
					return fmt.Errorf("unknown mode %q", mode)
				}
				modes = []optimize.Mode{m}
			}
			cat, err := cfg.BuildCatalog()
			if err != nil {
				return err
			}
			training, err := outcome.Load(train, cat)
			if err != nil {
				return err
			}
			held, err := outcome.Load(test, cat)
			if err != nil {
				return err
			}
			em, err := embed.Ensure(cmd.Context(), cfg.Embedder.Dir, cfg.AutoDownload(), logf)
			if err != nil {
				return err
			}
			profile, err := outcome.Train(training, em)
			if err != nil {
				return err
			}
			p, err := predict.New(em, predict.DefaultConfig())
			if err != nil {
				return err
			}
			objs := cfg.Objectives()
			reports, err := eval.ReplayModes(cat, p, profile, held, modes, objs)
			if err != nil {
				return err
			}
			if *jsonOut {
				if err := printJSON(reports); err != nil {
					return err
				}
			} else {
				for _, r := range reports {
					eval.PrintReplay(os.Stdout, r)
				}
			}
			if requireGain {
				for _, r := range reports {
					if ci := r.Bootstrap; ci == nil || ci.Feasible != ci.Draws || ci.Low <= 0 {
						return fmt.Errorf("%s: cannot establish a positive matched-budget score gain across the 95%% interval", r.Mode)
					}
				}
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&train, "train", "", "training outcomes JSONL")
	cmd.Flags().StringVar(&test, "test", "", "held-out outcomes JSONL")
	cmd.Flags().StringVar(&mode, "mode", "all", "all|balance|cost|quality|fast")
	cmd.Flags().BoolVar(&requireGain, "require-gain", false, "fail unless every selected mode beats the cost-matched baseline across the paired 95% interval")
	return cmd
}
